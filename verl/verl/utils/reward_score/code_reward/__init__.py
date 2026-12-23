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

"""Code reward for LiveCodeBench and HumanEval."""

from __future__ import annotations

import base64
import json
import pickle
import traceback
import zlib

LIVECODEBENCH_SOURCES = {
    "livecodebench/code_generation_lite",
    "livecodebench/code_generation",
    "LCB_v6",
}
# PRIME-RL/Eurus-2-RL-Data code sources (stdin/stdout test cases).
# Preprocess unifies data_source to "Eurus2_code"; keep raw sources for older parquet.
EURUS2_CODE_SOURCES = {
    "Eurus2_code",
    "taco",
    "apps",
    "codeforces",
    "codecontests",
}
HUMANEVAL_SOURCES = {"HumanEval", "evalplus/humanevalplus", "humanevalplus"}


def _load_test_cases(ground_truth: str) -> dict:
    try:
        return json.loads(ground_truth)
    except Exception:
        payload = pickle.loads(zlib.decompress(base64.b64decode(ground_truth.encode("utf-8"))))
        return json.loads(payload)


def _score_with_code_sandbox(solution_str: str, ground_truth: str, max_test_cases: int | None = None) -> dict:
    try:
        test_cases = _load_test_cases(ground_truth)
    except Exception as exc:
        print(f"[code_reward] Failed to parse test cases: {exc}")
        return {"score": 0.0, "acc": False, "pred": ""}

    from verl.utils.reward_score.code_reward.code_sandbox import evaluate_solution

    return evaluate_solution(solution_str, test_cases, max_test_cases=max_test_cases)


def _score_livecodebench(solution_str: str, ground_truth: str) -> dict:
    return _score_with_code_sandbox(solution_str, ground_truth)


def _score_code_tests(solution_str: str, ground_truth: str) -> dict:
    return _score_with_code_sandbox(solution_str, ground_truth)


def compute_score(data_source: str, solution_str: str, ground_truth: str, extra_info=None):
    if data_source in LIVECODEBENCH_SOURCES | EURUS2_CODE_SOURCES:
        return _score_livecodebench(solution_str, str(ground_truth))
    if data_source in HUMANEVAL_SOURCES:
        return _score_code_tests(solution_str, str(ground_truth))
    raise NotImplementedError(f"Unsupported code data_source={data_source!r}")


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
        res = compute_score(data_source, solution_str, str(ground_truth), extra_info=extra_info)
        if isinstance(res, dict):
            return res
        if isinstance(res, (int, float, bool)):
            return float(res)
        return float(res[0])
    except Exception as exc:
        print(f"[ERROR] code_reward failed for {data_source}: {exc}")
        traceback.print_exc()
        raise
