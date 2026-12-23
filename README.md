# Are Full Rollouts Necessary for On-Policy Distillation?

Official code release for the paper **"Are Full Rollouts Necessary for On-Policy Distillation?"** (AAAI 2027).

[![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2605.31490) [![Code](https://img.shields.io/badge/GitHub-POPD--TOPD-000000?style=for-the-badge&logo=github&logoColor=white)](https://github.com/zhyaoch/POPD-TOPD)

## Overview

This repository implements rollout-horizon control for on-policy distillation (OPD):

- **POPD (Progressive OPD)**: progressively expands the rollout horizon during training: `H_k = min(T_max, H_0 + ΔH * floor(k / Δk))`.
- **TOPD (Truncated OPD)**: uses a fixed truncated rollout horizon throughout training while validating on full rollouts.
- **Sequence-level OPD**: supports discounted return-to-go advantages via `opd_gamma=1` with `LOG_PROB_TOP_K=0`.
- **Multi-teacher OPD**: jointly distills a math teacher and a code teacher into one student.

The codebase is based on [verl](https://github.com/verl-project/verl) v0.7.0 and was run on a single node of 8 NVIDIA H20 GPUs.

## Repository Structure

```
.
├── OPD_math.sh / POPD_math.sh / TOPD_math.sh     # Math (DAPO-Math-17k) training scripts
├── OPD_code.sh / POPD_code.sh / TOPD_code.sh     # Code (Eurus-2-RL-Data) training scripts
├── OPD_multitask.sh / POPD_multitask.sh / TOPD_multitask.sh
│                                                 # Multi-teacher (math + code) scripts
├── datasets/                                     # Math data (see datasets/README.md)
├── scripts/
│   ├── preprocess_code_datasets.py               # Code data -> verl parquet
│   └── run_preprocess_code_datasets.sh
└── verl/                                         # Modified verl (v0.7.0)
```

## Installation

```bash
conda create -n verl python==3.12
conda activate verl

cd verl
USE_MEGATRON=0 bash scripts/install_vllm_sglang_mcore.sh
cd ..

pip install -e verl
pip install math-verify latex2sympy2_extended sympy
```

## Data and Models

- **Math**: `datasets/dapo-math-17k.parquet` (training) and `datasets/math/{AIME24,AIME25,AMC23}/test.parquet` (validation) are included.
- **Code**: data is not included. Prepare it following `datasets/README.md`.
- **Models**: place checkpoints under `./models/<org>/<name>` or override the paths with environment variables. The scripts default to the first row of each task below.

| Task | Student | Teacher(s) | Max response length |
|---|---|---|---|
| Math | `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` | `thunlp/JustRL-DeepSeek-1.5B` | 15360 |
| Math | `nvidia/OpenMath-Nemotron-1.5B` | `thunlp/JustRL-Nemotron-1.5B` | 15360 |
| Math | `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` | `Skywork/Skywork-OR1-7B` | 16384 |
| Math | `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` | `Skywork/Skywork-OR1-7B` | 16384 |
| Code | `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` | `nvidia/Nemotron-Research-Reasoning-Qwen-1.5B` | 8192 |
| Code | `Qwen/Qwen3-4B` | `nvidia/Nemotron-Research-GooseReason-4B-Instruct` | 8192 |
| Multi-teacher | `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` | `thunlp/JustRL-DeepSeek-1.5B` (math), `nvidia/Nemotron-Research-Reasoning-Qwen-1.5B` (code) | 15360 (math), 8192 (code) |

## Training

All scripts default to 8 GPUs on one node. Use `CONDA_ENV=/path/to/env` to prepend a conda environment to `PATH`.

```bash
# Math
bash OPD_math.sh
LOG_PROB_TOP_K=0 OPD_GAMMA=1.0 bash OPD_math.sh   # sequence-level OPD
bash POPD_math.sh
bash TOPD_math.sh
RHO=0.5 bash TOPD_math.sh

# Code (prepare data first; see datasets/README.md)
TASKS=eurus2,lcb_v6,humaneval bash scripts/run_preprocess_code_datasets.sh
bash OPD_code.sh
bash POPD_code.sh
RHO=0.1 bash TOPD_code.sh
RHO=0.5 bash TOPD_code.sh

# Multi-teacher
bash OPD_multitask.sh
bash POPD_multitask.sh
RHO=0.1 bash TOPD_multitask.sh
RHO=0.5 bash TOPD_multitask.sh
```

## Citation

If you find this work useful, please consider citing our paper:

```bibtex
@article{popdtopd2026,
      title={Are Full Rollouts Necessary for On-Policy Distillation?},
      author={Yaocheng Zhang and Jiajun Chai and Yuqian Fu and Songjun Tu and Xiaohan Wang and Wei Lin and Guojun Yin and Qichao Zhang and Yuanheng Zhu and Dongbin Zhao},
      year={2026},
      journal={arXiv preprint arXiv:2605.31490},
}
```

## Acknowledgments

This repository builds on [verl](https://github.com/verl-project/verl), [Rethinking-OPD](https://github.com/Thinking-Space/Rethinking-OPD), and [SDPO](https://github.com/lasgroup/SDPO) (code sandbox). See `NOTICE` for details.
