#!/bin/bash
#
# Truncated OPD (TOPD) with multi-teacher distillation (math + code).
#
# Fixed truncated rollout horizon per task: math H = rho * 15360, code H = rho * 8192.
# Prepare code data first:
#   TASKS=eurus2,lcb_v6,humaneval bash scripts/run_preprocess_code_datasets.sh
# Usage: RHO=0.1 bash TOPD_multitask.sh  (or RHO=0.5)
#
set -x
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}/verl:${PYTHONPATH:-}"
DATA_ROOT="${DATA_ROOT:-${SCRIPT_DIR}}"
echo "[preflight] SCRIPT_DIR=${SCRIPT_DIR}"
echo "[preflight] DATA_ROOT=${DATA_ROOT}"

# Optionally put a conda env first on PATH: CONDA_ENV=/path/to/env bash this_script.sh
if [ -n "${CONDA_ENV:-}" ]; then
    export PATH="${CONDA_ENV}/bin:${PATH}"
fi

LOG_DIR=${LOG_DIR:-logs}
mkdir -p "$LOG_DIR"
LOG_FILE="${LOG_DIR}/run_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1
echo "Log file: $LOG_FILE"
echo "Start time: $(date)"

export N_GPUS_PER_NODE=${N_GPUS_PER_NODE:-8}
export NNODES=${NNODES:-1}
export SKIP_RAY_START=${SKIP_RAY_START:-0}
if [ "${SKIP_RAY_START}" != "1" ]; then
    ray stop --force
fi
export RAY_memory_usage_threshold=0.99
export CUDA_LAUNCH_BLOCKING=1
export PYTHONUNBUFFERED=1
export PROJECT_NAME='OnPolicyDistillation-Multitask'
export TORCH_NCCL_BLOCKING_WAIT=1
export NCCL_TIMEOUT=7200
export TORCH_DISTRIBUTED_DEBUG=INFO
export ADV_ESTIMATOR=token_reward_direct
export GRPO_OUTCOME_WEIGHT=1.0
export OPD_GAMMA=${OPD_GAMMA:-0.0}

# Shared rollout / optim
export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-2048}
export MINI_BATCH_SIZE=${MINI_BATCH_SIZE:-64}
export TEMPERATURE=${TEMPERATURE:-1.0}
export REPETITION_PENALTY=${REPETITION_PENALTY:-1.0}
export N_RESPONSES=${N_RESPONSES:-4}
export USE_KL=${USE_KL:-False}
export ENABLE_FORMAT_REWARD=${ENABLE_FORMAT_REWARD:-False}
export MODEL_DTYPE=${MODEL_DTYPE:-fp32}
export LOSS_AGG_MODE=${LOSS_AGG_MODE:-"token-mean"}
export EVAL_FREQ=${EVAL_FREQ:-5}

# ---- Math task (aligned with POPD_math.sh) ----
export MATH_TRAIN_DATASET=${MATH_TRAIN_DATASET:-${DATA_ROOT}/datasets/dapo-math-17k.parquet}
export RHO=${RHO:-0.1}
export MATH_TMAX_RESP_LENGTH=${MATH_TMAX_RESP_LENGTH:-15360}
export MATH_MAX_RESP_LENGTH=${MATH_MAX_RESP_LENGTH:-$(python3 -c "import math; print(math.ceil(${MATH_TMAX_RESP_LENGTH} * ${RHO}))")}
export MATH_PROGRESSIVE_OPD_ENABLE=${MATH_PROGRESSIVE_OPD_ENABLE:-False}
export MATH_PROGRESSIVE_MIN_RESP_LENGTH=${MATH_PROGRESSIVE_MIN_RESP_LENGTH:-360}
export MATH_PROGRESSIVE_RAMP_STEPS=${MATH_PROGRESSIVE_RAMP_STEPS:-400}
export MATH_TEACHER_TEMPERATURE=${MATH_TEACHER_TEMPERATURE:-1.0}
export MATH_LOG_PROB_TOP_K=${MATH_LOG_PROB_TOP_K:-16}
export MATH_TOP_K_STRATEGY=${MATH_TOP_K_STRATEGY:-"only_stu"}
export MATH_REWARD_WEIGHT_MODE=${MATH_REWARD_WEIGHT_MODE:-"student_p"}
export MATH_TEACHER_PATH=${MATH_TEACHER_PATH:-${MODEL_ROOT:-./models}/thunlp/JustRL-DeepSeek-1.5B}
export MATH_TEACHER_PARAM_OFFLOAD=${MATH_TEACHER_PARAM_OFFLOAD:-True}

# ---- Code task (aligned with POPD_code_new.sh) ----
export CODE_TRAIN_DATASET=${CODE_TRAIN_DATASET:-${DATA_ROOT}/datasets/eurus2-code-train.parquet}
export CODE_TMAX_RESP_LENGTH=${CODE_TMAX_RESP_LENGTH:-8192}
export CODE_MAX_RESP_LENGTH=${CODE_MAX_RESP_LENGTH:-$(python3 -c "import math; print(math.ceil(${CODE_TMAX_RESP_LENGTH} * ${RHO}))")}
export CODE_PROGRESSIVE_OPD_ENABLE=${CODE_PROGRESSIVE_OPD_ENABLE:-False} 
export CODE_PROGRESSIVE_MIN_RESP_LENGTH=${CODE_PROGRESSIVE_MIN_RESP_LENGTH:-360}
export CODE_PROGRESSIVE_RAMP_STEPS=${CODE_PROGRESSIVE_RAMP_STEPS:-300}
export CODE_TEACHER_TEMPERATURE=${CODE_TEACHER_TEMPERATURE:-1.0}
export CODE_LOG_PROB_TOP_K=${CODE_LOG_PROB_TOP_K:-16}
export CODE_TOP_K_STRATEGY=${CODE_TOP_K_STRATEGY:-"only_stu"}
export CODE_REWARD_WEIGHT_MODE=${CODE_REWARD_WEIGHT_MODE:-"student_p"}
export CODE_TEACHER_PATH=${CODE_TEACHER_PATH:-${MODEL_ROOT:-./models}/nvidia/Nemotron-Research-Reasoning-Qwen-1.5B}
export CODE_TEACHER_PARAM_OFFLOAD=${CODE_TEACHER_PARAM_OFFLOAD:-True}

# Global padding / vLLM upper bound = max of both task response lengths
export MAX_RESP_LENGTH=$(( MATH_MAX_RESP_LENGTH > CODE_MAX_RESP_LENGTH ? MATH_MAX_RESP_LENGTH : CODE_MAX_RESP_LENGTH ))
export MAX_VAL_RESP_LENGTH=${MAX_VAL_RESP_LENGTH:-30720}
export MAX_MODEL_LEN=$(( MAX_RESP_LENGTH + MAX_PROMPT_LENGTH > MAX_VAL_RESP_LENGTH + MAX_PROMPT_LENGTH ? MAX_RESP_LENGTH + MAX_PROMPT_LENGTH : MAX_VAL_RESP_LENGTH + MAX_PROMPT_LENGTH ))

# Multitask schedule
export MULTITASK_SCHEDULE=${MULTITASK_SCHEDULE:-data_ratio}
export MULTITASK_BLOCK_SIZE=${MULTITASK_BLOCK_SIZE:-1}
export MULTITASK_MIN_FRAC=${MULTITASK_MIN_FRAC:-0.2}
export MULTITASK_MAX_FRAC=${MULTITASK_MAX_FRAC:-0.8}

# Val: math + code benchmarks
export MATH_TEST_DATA_DIR=${MATH_TEST_DATA_DIR:-${DATA_ROOT}/datasets/math}
export CODE_TEST_DATA_DIR=${CODE_TEST_DATA_DIR:-${DATA_ROOT}/datasets/code}
TEST_DATASET=${TEST_FILE:-["$MATH_TEST_DATA_DIR/AIME25/test.parquet", "$MATH_TEST_DATA_DIR/AMC23/test.parquet", "$MATH_TEST_DATA_DIR/AIME24/test.parquet", "$CODE_TEST_DATA_DIR/LCB_v6/test.parquet", "$CODE_TEST_DATA_DIR/HumanEval/test.parquet"]}

# Fail fast if val files are missing (common when running from a worktree without datasets/).
for f in \
    "$MATH_TRAIN_DATASET" \
    "$CODE_TRAIN_DATASET" \
    "$MATH_TEST_DATA_DIR/AIME24/test.parquet" \
    "$CODE_TEST_DATA_DIR/LCB_v6/test.parquet" \
    "$CODE_TEST_DATA_DIR/HumanEval/test.parquet"
do
    if [ ! -f "$f" ]; then
        echo "ERROR: missing dataset file: $f"
        echo "Hint: export DATA_ROOT=/path/to/POPD-TOPD (directory containing datasets/),"
        echo "  or create/symlink ${DATA_ROOT}/datasets to a directory containing math/, code/ and eurus2-code-train.parquet"
        exit 1
    fi
done
echo "[preflight] MATH_TRAIN_DATASET=$MATH_TRAIN_DATASET"
echo "[preflight] CODE_TRAIN_DATASET=$CODE_TRAIN_DATASET"
echo "[preflight] TEST_DATASET=$TEST_DATASET"

# Math: avg@16 (AIME/AMC); Code: pass@1 (HumanEval/LCB v6)
export MATH_VAL_N=${MATH_VAL_N:-16}
export CODE_VAL_N=${CODE_VAL_N:-1}

export ACTOR_MODEL_PATH=${ACTOR_MODEL_PATH:-${MODEL_ROOT:-./models}/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B}
export ACTOR_MODEL_NAME=$(basename "$ACTOR_MODEL_PATH")
export MATH_TEACHER_NAME=$(basename "$MATH_TEACHER_PATH")
export CODE_TEACHER_NAME=$(basename "$CODE_TEACHER_PATH")

export PROJECT_PATH=checkpoint
export PARALLEL_SIZE=1
export CKPT_PATH=${PROJECT_PATH}/${ADV_ESTIMATOR}_multitask_${ACTOR_MODEL_NAME}_math-${MATH_TEACHER_NAME}_code-${CODE_TEACHER_NAME}_${MAX_RESP_LENGTH}-$(date +%Y-%m-%d_%H-%M-%S)
export OUTLINES_CACHE_DIR=~/.cache/outlines/$(python3 -c 'import uuid; print(uuid.uuid4())')
export NCCL_DEBUG=WARN
export TOKENIZERS_PARALLELISM=true
export SWANLAB_LOG_DIR=${PROJECT_PATH}/swanlab_log
export HYDRA_FULL_ERROR=1
export EXPERIMENT_NAME=${ADV_ESTIMATOR}_multitask_${ACTOR_MODEL_NAME}_${MAX_RESP_LENGTH}-$(date +%Y-%m-%d_%H-%M-%S)

# Placeholder global reward_model.path (overridden per-task via multitask_opd.tasks.*.teacher)
export REWARD_MODEL_PATH=$MATH_TEACHER_PATH

KL_ARGS=""
if [ "$USE_KL" = "True" ]; then
    KL_ARGS="actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.005 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl"
else
    KL_ARGS="actor_rollout_ref.actor.use_kl_loss=False"
fi

PPO_MAX_TOKEN_LEN_PER_GPU=$(( ((MAX_PROMPT_LENGTH + MAX_RESP_LENGTH) > 32768) ? (MAX_PROMPT_LENGTH + MAX_RESP_LENGTH) : 32768))
echo "PPO_MAX_TOKEN_LEN_PER_GPU: $PPO_MAX_TOKEN_LEN_PER_GPU"
echo "MAX_MODEL_LEN: $MAX_MODEL_LEN (math_resp=$MATH_MAX_RESP_LENGTH code_resp=$CODE_MAX_RESP_LENGTH)"

if [ "${SKIP_RAY_START}" != "1" ]; then
    ray start --head
    sleep 5
fi

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=$ADV_ESTIMATOR \
    algorithm.grpo_outcome_weight=$GRPO_OUTCOME_WEIGHT \
    algorithm.opd_gamma=$OPD_GAMMA \
    data.shuffle=False \
    data.train_files="$MATH_TRAIN_DATASET" \
    data.val_files="$TEST_DATASET" \
    data.train_batch_size=$((${MINI_BATCH_SIZE}*${PARALLEL_SIZE})) \
    data.max_prompt_length=$MAX_PROMPT_LENGTH \
    data.max_response_length=$MAX_RESP_LENGTH \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path=$ACTOR_MODEL_PATH \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_activation_offload=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=$MINI_BATCH_SIZE \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$PPO_MAX_TOKEN_LEN_PER_GPU \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=$PARALLEL_SIZE \
    $KL_ARGS \
    actor_rollout_ref.actor.loss_agg_mode=$LOSS_AGG_MODE \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.actor.fsdp_config.forward_prefetch=True \
    actor_rollout_ref.actor.fsdp_config.model_dtype=$MODEL_DTYPE \
    actor_rollout_ref.rollout.max_num_batched_tokens=$PPO_MAX_TOKEN_LEN_PER_GPU \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.fsdp_config.model_dtype=$MODEL_DTYPE \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.temperature=$TEMPERATURE \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    +actor_rollout_ref.rollout.log_prob_top_k=$MATH_LOG_PROB_TOP_K \
    +actor_rollout_ref.rollout.top_k_strategy=$MATH_TOP_K_STRATEGY \
    +actor_rollout_ref.rollout.reward_weight_mode=$MATH_REWARD_WEIGHT_MODE \
    +actor_rollout_ref.rollout.teacher_temperature=$MATH_TEACHER_TEMPERATURE \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$PARALLEL_SIZE \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.7 \
    actor_rollout_ref.rollout.max_model_len=$MAX_MODEL_LEN \
    actor_rollout_ref.rollout.n=$N_RESPONSES \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    +actor_rollout_ref.rollout.val_kwargs.max_tokens=$MAX_VAL_RESP_LENGTH \
    actor_rollout_ref.rollout.val_kwargs.n=$MATH_VAL_N \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.7 \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
    actor_rollout_ref.rollout.repetition_penalty=$REPETITION_PENALTY \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    reward_model.enable=True \
    +reward_model.reward_kwargs.enable_format_reward=$ENABLE_FORMAT_REWARD \
    reward_model.model.path=$REWARD_MODEL_PATH \
    reward_model.model.input_tokenizer=null \
    reward_model.model.use_remove_padding=True \
    reward_model.model.fsdp_config.param_offload=True \
    +reward_model.model.dtype=$MODEL_DTYPE \
    reward_model.micro_batch_size_per_gpu=24 \
    custom_reward_function.path="verl/verl/utils/reward_score/multitask_reward.py" \
    custom_reward_function.name=reward_func \
    ++multitask_opd.enable=True \
    ++multitask_opd.schedule=$MULTITASK_SCHEDULE \
    ++multitask_opd.block_size=$MULTITASK_BLOCK_SIZE \
    ++multitask_opd.ratio_clamp.min_frac=$MULTITASK_MIN_FRAC \
    ++multitask_opd.ratio_clamp.max_frac=$MULTITASK_MAX_FRAC \
    ++multitask_opd.tasks.math.train_files="$MATH_TRAIN_DATASET" \
    ++multitask_opd.tasks.math.max_response_length=$MATH_MAX_RESP_LENGTH \
    ++multitask_opd.tasks.math.progressive_opd.enable=$MATH_PROGRESSIVE_OPD_ENABLE \
    ++multitask_opd.tasks.math.progressive_opd.min_response_length=$MATH_PROGRESSIVE_MIN_RESP_LENGTH \
    ++multitask_opd.tasks.math.progressive_opd.max_response_length=$MATH_MAX_RESP_LENGTH \
    ++multitask_opd.tasks.math.progressive_opd.ramp_steps=$MATH_PROGRESSIVE_RAMP_STEPS \
    ++multitask_opd.tasks.math.teacher_temperature=$MATH_TEACHER_TEMPERATURE \
    ++multitask_opd.tasks.math.log_prob_top_k=$MATH_LOG_PROB_TOP_K \
    ++multitask_opd.tasks.math.top_k_strategy=$MATH_TOP_K_STRATEGY \
    ++multitask_opd.tasks.math.reward_weight_mode=$MATH_REWARD_WEIGHT_MODE \
    ++multitask_opd.tasks.math.teacher.path=$MATH_TEACHER_PATH \
    ++multitask_opd.tasks.math.teacher.dtype=$MODEL_DTYPE \
    ++multitask_opd.tasks.math.teacher.param_offload=$MATH_TEACHER_PARAM_OFFLOAD \
    ++multitask_opd.tasks.code.train_files="$CODE_TRAIN_DATASET" \
    ++multitask_opd.tasks.code.max_response_length=$CODE_MAX_RESP_LENGTH \
    ++multitask_opd.tasks.code.progressive_opd.enable=$CODE_PROGRESSIVE_OPD_ENABLE \
    ++multitask_opd.tasks.code.progressive_opd.min_response_length=$CODE_PROGRESSIVE_MIN_RESP_LENGTH \
    ++multitask_opd.tasks.code.progressive_opd.max_response_length=$CODE_MAX_RESP_LENGTH \
    ++multitask_opd.tasks.code.progressive_opd.ramp_steps=$CODE_PROGRESSIVE_RAMP_STEPS \
    ++multitask_opd.tasks.code.teacher_temperature=$CODE_TEACHER_TEMPERATURE \
    ++multitask_opd.tasks.code.log_prob_top_k=$CODE_LOG_PROB_TOP_K \
    ++multitask_opd.tasks.code.top_k_strategy=$CODE_TOP_K_STRATEGY \
    ++multitask_opd.tasks.code.reward_weight_mode=$CODE_REWARD_WEIGHT_MODE \
    ++multitask_opd.tasks.code.teacher.path=$CODE_TEACHER_PATH \
    ++multitask_opd.tasks.code.teacher.dtype=$MODEL_DTYPE \
    ++multitask_opd.tasks.code.teacher.param_offload=$CODE_TEACHER_PARAM_OFFLOAD \
    trainer.val_before_train=True \
    trainer.log_val_generations=2 \
    trainer.logger=['console','tensorboard'] \
    trainer.project_name=$PROJECT_NAME \
    trainer.experiment_name=$EXPERIMENT_NAME \
    trainer.validation_data_dir=validation_log/$EXPERIMENT_NAME \
    trainer.n_gpus_per_node=$N_GPUS_PER_NODE \
    trainer.nnodes=$NNODES \
    trainer.save_freq=100 \
    trainer.test_freq=$EVAL_FREQ \
    ++trainer.val_n_by_ability.math=$MATH_VAL_N \
    ++trainer.val_n_by_ability.code=$CODE_VAL_N \
    trainer.total_epochs=1 \
    trainer.default_local_dir="$CKPT_PATH"

