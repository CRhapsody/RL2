"""Debug script to check GPU memory after FSDP actor init and offload."""
import os
os.environ["HF_HOME"] = "/data"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM, AutoConfig
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
import functools

def main():
    dist.init_process_group("nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    
    def log(msg):
        free, total = torch.cuda.mem_get_info(local_rank)
        print(f"[Rank {local_rank}] {msg} | GPU free: {free/1e9:.2f} GB / {total/1e9:.2f} GB total, used: {(total-free)/1e9:.2f} GB", flush=True)
    
    log("Step 0: Before anything")
    
    # Load model on CPU (like offload_model=True does)
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-1.7B-Base",
        trust_remote_code=True,
        attn_implementation="flash_attention_2"
    )
    log("Step 1: After loading model to CPU")
    
    # Enable gradient checkpointing
    model.gradient_checkpointing_enable()
    
    # Setup FSDP (like prepare_dp_model)
    transformer_layer_cls = {
        type(m) for name in model._no_split_modules 
        for m in model.modules() if m.__class__.__name__ == name
    }
    auto_wrap_policy = functools.partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls=transformer_layer_cls
    )
    mixed_precision = MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.bfloat16,
        buffer_dtype=torch.bfloat16
    )
    
    def _param_init_fn(module):
        module.to_empty(device=torch.cuda.current_device(), recurse=False)
    
    world_size = dist.get_world_size()
    device_mesh = dist.device_mesh.init_device_mesh(
        "cuda",
        mesh_dim_names=("ddp", "fsdp"),
        mesh_shape=(1, world_size)
    )
    
    log("Step 2: Before FSDP wrapping")
    
    model = FSDP(
        model,
        auto_wrap_policy=auto_wrap_policy,
        sharding_strategy=ShardingStrategy.HYBRID_SHARD,
        mixed_precision=mixed_precision,
        param_init_fn=_param_init_fn,
        sync_module_states=True,
        device_mesh=device_mesh,
        device_id=torch.cuda.current_device()
    )
    
    log("Step 3: After FSDP wrapping")
    
    # Create optimizer (like _prepare_model_optimizer)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-6, weight_decay=0.01)
    log("Step 4: After optimizer creation")
    
    # Offload model to CPU (like _load_model_to_device("cpu"))
    from torch.distributed.fsdp._runtime_utils import _lazy_init
    torch.cuda.empty_cache()
    _lazy_init(model, model)
    for handle in model._all_handles:
        if handle._offload_params:
            continue
        flat_param = handle.flat_param
        handle.flat_param_to("cpu", non_blocking=True)
        flat_param._local_shard = flat_param.data
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    
    log("Step 5: After offloading model to CPU + empty_cache")
    
    # Show all GPUs from rank 0
    if local_rank == 0:
        for i in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(i)
            print(f"  GPU {i}: free={free/1e9:.2f} GB, used={(total-free)/1e9:.2f} GB", flush=True)
    
    dist.barrier()
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
