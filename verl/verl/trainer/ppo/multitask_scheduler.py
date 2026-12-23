# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Deterministic weighted task scheduler for homogeneous multitask OPD."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence


def _gcd_many(values: Sequence[int]) -> int:
    g = 0
    for v in values:
        g = math.gcd(g, abs(int(v)))
    return g or 1


def clamp_fractions(
    weights: Mapping[str, float],
    min_frac: Optional[float] = None,
    max_frac: Optional[float] = None,
) -> dict[str, float]:
    """Clamp per-task fractions then renormalize so they still sum to 1."""
    names = list(weights.keys())
    raw = [max(0.0, float(weights[n])) for n in names]
    total = sum(raw)
    if total <= 0:
        raise ValueError(f"All multitask weights are non-positive: {weights}")
    fracs = [w / total for w in raw]

    if min_frac is None and max_frac is None:
        return {n: f for n, f in zip(names, fracs)}

    min_frac = 0.0 if min_frac is None else float(min_frac)
    max_frac = 1.0 if max_frac is None else float(max_frac)
    if not (0.0 <= min_frac <= max_frac <= 1.0):
        raise ValueError(f"Invalid ratio_clamp: min_frac={min_frac}, max_frac={max_frac}")
    if min_frac * len(names) > 1.0 + 1e-8:
        raise ValueError(f"min_frac={min_frac} cannot be satisfied for {len(names)} tasks")

    clamped = [min(max(f, min_frac), max_frac) for f in fracs]
    c_total = sum(clamped)
    if c_total <= 0:
        raise ValueError(f"Clamped fractions collapsed to zero: {weights}")
    return {n: c / c_total for n, c in zip(names, clamped)}


def fractions_to_int_weights(fracs: Mapping[str, float], precision: int = 1000) -> dict[str, int]:
    """Convert fractions to small positive integers for round-robin scheduling."""
    names = list(fracs.keys())
    scaled = [max(1, int(round(float(fracs[n]) * precision))) for n in names]
    g = _gcd_many(scaled)
    return {n: s // g for n, s in zip(names, scaled)}


@dataclass
class TaskScheduler:
    """Weighted round-robin over homogeneous task steps.

    ``schedule``:
      - ``data_ratio`` / ``manual_ratio``: same weighted RR using ``weights``
      - ``block``: emit the same task for ``block_size`` consecutive picks, cycling
        the underlying RR sequence more slowly
    """

    task_names: list[str]
    weights: dict[str, int]
    schedule: str = "data_ratio"
    block_size: int = 1
    num_samples: Optional[dict[str, int]] = None

    def __post_init__(self) -> None:
        if not self.task_names:
            raise ValueError("TaskScheduler requires at least one task")
        missing = [t for t in self.task_names if t not in self.weights]
        if missing:
            raise ValueError(f"Missing weights for tasks: {missing}")
        self.weights = {t: max(1, int(self.weights[t])) for t in self.task_names}
        self.block_size = max(1, int(self.block_size))
        self._sequence = self._build_sequence()
        total_w = sum(self.weights.values())
        self.ratio = {t: self.weights[t] / total_w for t in self.task_names}

    @classmethod
    def from_num_samples(
        cls,
        num_samples: Mapping[str, int],
        *,
        schedule: str = "data_ratio",
        manual_ratio: Optional[Mapping[str, float]] = None,
        block_size: int = 1,
        min_frac: Optional[float] = None,
        max_frac: Optional[float] = None,
    ) -> "TaskScheduler":
        task_names = list(num_samples.keys())
        if schedule == "manual_ratio":
            if not manual_ratio:
                raise ValueError("schedule=manual_ratio requires multitask_opd.ratio")
            base = {t: float(manual_ratio[t]) for t in task_names}
        else:
            # data_ratio and block both start from dataset sizes
            base = {t: float(max(1, int(num_samples[t]))) for t in task_names}

        fracs = clamp_fractions(base, min_frac=min_frac, max_frac=max_frac)
        weights = fractions_to_int_weights(fracs)
        return cls(
            task_names=task_names,
            weights=weights,
            schedule=schedule,
            block_size=block_size,
            num_samples={t: int(num_samples[t]) for t in task_names},
        )

    def _build_sequence(self) -> list[str]:
        # Bresenham-style fair round-robin over integer weights.
        total = sum(self.weights.values())
        acc = {t: 0 for t in self.task_names}
        seq: list[str] = []
        for _ in range(total):
            best_t = self.task_names[0]
            best_val = -1
            for t in self.task_names:
                acc[t] += self.weights[t]
                if acc[t] > best_val:
                    best_val = acc[t]
                    best_t = t
            acc[best_t] -= total
            seq.append(best_t)
        return seq

    def next(self, step: int) -> str:
        """Pick task for global training step (1-indexed or 0-indexed both ok)."""
        idx = int(step) % len(self._sequence)
        if self.schedule == "block":
            block_idx = (int(step) // self.block_size) % len(self._sequence)
            return self._sequence[block_idx]
        return self._sequence[idx]

    def metrics(self) -> dict[str, float | str | int]:
        out: dict[str, float | str | int] = {
            "multitask/block_size": self.block_size,
        }
        # Encode schedule as a stable numeric id for scalar loggers.
        schedule_id = {"data_ratio": 0, "manual_ratio": 1, "block": 2}.get(self.schedule, -1)
        out["multitask/schedule_id"] = schedule_id
        for t, r in self.ratio.items():
            out[f"multitask/ratio/{t}"] = float(r)
            out[f"multitask/weight/{t}"] = int(self.weights[t])
            if self.num_samples is not None:
                out[f"multitask/num_samples/{t}"] = int(self.num_samples[t])
        return out
