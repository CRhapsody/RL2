#!/bin/bash
# 激活虚拟环境
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../.venv/bin/activate"

export WANDB_MODE=offline
export CUDA_VISIBLE_DEVICES=4,5,6,7

export HF_HOME=/data
export HF_ENDPOINT=https://hf-mirror.com
export HYDRA_FULL_ERROR=1

torchrun \
    --nproc_per_node=4 \
    -m RL2.trainer.ppo \
    rollout.train.path=Chenmien/EmptyDataset \
    rollout.train.prompts_per_rollout=64 \
    rollout.train.sampling_params.max_new_tokens=1024 \
    rollout.test.path=Chenmien/EmptyDataset \
    rollout.test.prompts_per_rollout=64 \
    rollout.env_path=envs/gem.py \
    actor.model_name=Qwen/Qwen3-1.7B-Base \
    actor.max_length_per_device=4096 \
    rollout.server_args.mem_fraction_static=0.8 \
    +rollout.server_args.disable_cuda_graph=true \
    adv.norm_var=true \
    trainer.project=GEM \
    trainer.experiment_name=letter-counting_qwen3-1.7b_reinforce \
    trainer.total_steps=512 \
    trainer.save_freq=64