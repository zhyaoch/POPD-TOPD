# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

"""Unit tests for sequence-level OPD via algorithm.opd_gamma."""

from types import SimpleNamespace

import torch

from verl.trainer.ppo.core_algos import (
    _opd_discounted_returns,
    compute_token_reward_direct_advantage,
)


def _cfg(opd_gamma: float):
    return SimpleNamespace(opd_gamma=opd_gamma)


def test_opd_gamma_zero_matches_token_level():
    rewards = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32)
    mask = torch.ones_like(rewards)
    adv, ret = compute_token_reward_direct_advantage(rewards, mask, config=_cfg(0.0))
    assert torch.allclose(adv, rewards)
    assert torch.allclose(ret, rewards)


def test_opd_gamma_one_is_return_to_go():
    rewards = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32)
    mask = torch.ones_like(rewards)
    adv, _ = compute_token_reward_direct_advantage(rewards, mask, config=_cfg(1.0))
    expected = torch.tensor([[6.0, 5.0, 3.0]], dtype=torch.float32)
    assert torch.allclose(adv, expected)


def test_opd_gamma_half_manual_sequence():
    # A_t = r_t + 0.5 * A_{t+1}
    rewards = torch.tensor([[1.0, 2.0, 4.0]], dtype=torch.float32)
    mask = torch.ones_like(rewards)
    adv, _ = compute_token_reward_direct_advantage(rewards, mask, config=_cfg(0.5))
    # t=2: 4
    # t=1: 2 + 0.5*4 = 4
    # t=0: 1 + 0.5*4 = 3
    expected = torch.tensor([[3.0, 4.0, 4.0]], dtype=torch.float32)
    assert torch.allclose(adv, expected)


def test_opd_gamma_mask_no_leak_from_padding():
    rewards = torch.tensor([[1.0, 2.0, 99.0]], dtype=torch.float32)
    mask = torch.tensor([[1.0, 1.0, 0.0]], dtype=torch.float32)
    adv, _ = compute_token_reward_direct_advantage(rewards, mask, config=_cfg(1.0))
    # pad at t=2 must not contribute; A = [1+2, 2, 0]
    expected = torch.tensor([[3.0, 2.0, 0.0]], dtype=torch.float32)
    assert torch.allclose(adv, expected)


def test_opd_gamma_ignored_for_topk_3d():
    """Top-k path must not apply per-slot RTG; stay token-level even if opd_gamma=1."""
    rewards = torch.tensor(
        [
            [
                [1.0, 10.0],
                [2.0, 20.0],
                [3.0, 30.0],
            ]
        ],
        dtype=torch.float32,
    )
    mask = torch.ones(1, 3, dtype=torch.float32)
    adv, _ = compute_token_reward_direct_advantage(rewards, mask, config=_cfg(1.0))
    assert adv.shape == (1, 3, 2)
    assert torch.allclose(adv, rewards)


def test_opd_discounted_returns_helper_3d_mask():
    """Helper may still RTG 3D; advantage estimator must not use it for top-k."""
    rewards = torch.tensor(
        [
            [
                [1.0, 10.0],
                [2.0, 20.0],
                [9.0, 90.0],
            ]
        ],
        dtype=torch.float32,
    )
    mask = torch.tensor([[1.0, 1.0, 0.0]], dtype=torch.float32)
    out = _opd_discounted_returns(rewards, mask, gamma=1.0)
    expected = torch.tensor(
        [
            [
                [3.0, 30.0],
                [2.0, 20.0],
                [0.0, 0.0],
            ]
        ],
        dtype=torch.float32,
    )
    assert torch.allclose(out, expected)


def test_opd_gamma_none_config_defaults_to_token_level():
    rewards = torch.tensor([[1.0, -1.0]], dtype=torch.float32)
    mask = torch.ones_like(rewards)
    adv, _ = compute_token_reward_direct_advantage(rewards, mask, config=None)
    assert torch.allclose(adv, rewards)


if __name__ == "__main__":
    test_opd_gamma_zero_matches_token_level()
    test_opd_gamma_one_is_return_to_go()
    test_opd_gamma_half_manual_sequence()
    test_opd_gamma_mask_no_leak_from_padding()
    test_opd_gamma_ignored_for_topk_3d()
    test_opd_discounted_returns_helper_3d_mask()
    test_opd_gamma_none_config_defaults_to_token_level()
    print("all opd_gamma tests passed")
