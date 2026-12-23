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

"""Unified math/code reward router for multitask OPD."""

from __future__ import annotations

import traceback

from verl.utils.reward_score.code_reward import (
    EURUS2_CODE_SOURCES,
    HUMANEVAL_SOURCES,
    LIVECODEBENCH_SOURCES,
)
from verl.utils.reward_score.code_reward import reward_func as code_reward_func
from verl.utils.reward_score.ttrl_math import reward_func as math_reward_func

CODE_SOURCES = LIVECODEBENCH_SOURCES | EURUS2_CODE_SOURCES | HUMANEVAL_SOURCES


def _ability_from_extra_info(extra_info) -> str | None:
    if not isinstance(extra_info, dict):
        return None
    ability = extra_info.get("ability")
    if ability is None:
        return None
    return str(ability).lower()


def is_code_sample(data_source: str, extra_info=None) -> bool:
    ability = _ability_from_extra_info(extra_info)
    if ability == "code":
        return True
    if ability == "math":
        return False
    return data_source in CODE_SOURCES


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    if is_code_sample(data_source, extra_info):
        from verl.utils.reward_score.code_reward import compute_score as code_compute_score

        return code_compute_score(data_source, solution_str, ground_truth, extra_info=extra_info)
    from verl.utils.reward_score.ttrl_math import compute_score as math_compute_score

    return math_compute_score(solution_str, str(ground_truth))


def reward_func(
    data_source,
    solution_str,
    ground_truth,
    extra_info=None,
    sandbox_fusion_url=None,
    concurrent_semaphore=None,
    memory_limit_mb=None,
    **kwargs,
):
    try:
        if is_code_sample(data_source, extra_info):
            return code_reward_func(
                data_source,
                solution_str,
                ground_truth,
                extra_info=extra_info,
                sandbox_fusion_url=sandbox_fusion_url,
                concurrent_semaphore=concurrent_semaphore,
                memory_limit_mb=memory_limit_mb,
                **kwargs,
            )
        return math_reward_func(
            data_source,
            solution_str,
            ground_truth,
            extra_info=extra_info,
            sandbox_fusion_url=sandbox_fusion_url,
            concurrent_semaphore=concurrent_semaphore,
        )
    except Exception as exc:
        print(f"[ERROR] multitask_reward failed for data_source={data_source!r}: {exc}")
        traceback.print_exc()
        raise
