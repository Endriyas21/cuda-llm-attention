"""Tensor parallelism: every GPU holds a share of each layer's weights.

    q, k, v, gate and up projections   split by output, so each GPU gets whole heads
    o and down projections             split by input. Each GPU gets a partial result,
                                       and an all-reduce adds the partial results.
    embedding, norms and lm_head       every GPU has a full copy

So one layer needs two all-reduces, and all GPUs have the same hidden state after each.
Start one process per GPU with torchrun.
"""
import os
from dataclasses import replace

import torch
import torch.distributed as dist

from runtime.config import ModelConfig


def start():
    """Connects the processes that torchrun started. Returns (rank, number of processes)."""
    size = int(os.environ.get("WORLD_SIZE", 1))
    if size == 1:
        return 0, 1
    gpu = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(gpu)
    dist.init_process_group("nccl", device_id=torch.device("cuda", gpu))
    return dist.get_rank(), size


def stop():
    if dist.is_initialized():
        dist.destroy_process_group()


def all_reduce(x):
    """Adds x over all processes, in place."""
    dist.all_reduce(x)
    return x


def same_everywhere(x, what):
    """Raises an error if x differs between the processes."""
    if not dist.is_initialized():
        return
    first = x.clone()
    dist.broadcast(first, 0)
    differs = torch.tensor(int(not torch.equal(first, x)), device=x.device)
    if all_reduce(differs).item():
        raise RuntimeError(f"{what} are not the same on every GPU")


def _share(linear, rank, size, dim):
    """A smaller Linear with part number rank of the weights. dim 0: outputs, 1: inputs."""
    if dim == 1 and linear.bias is not None:
        raise ValueError("a bias on a layer split by input would be added once per GPU")
    # clone, so that the full weight can be freed
    weight = linear.weight.detach().chunk(size, dim)[rank].clone()
    out = torch.nn.Linear(weight.shape[1], weight.shape[0], linear.bias is not None, device="meta")
    out.weight = torch.nn.Parameter(weight, requires_grad=False)
    if linear.bias is not None:
        bias = linear.bias.detach().chunk(size)[rank].clone()
        out.bias = torch.nn.Parameter(bias, requires_grad=False)
    return out


def split_model(hf_model, rank, size):
    """Keeps only this process's share of the weights. Returns the config of the share."""
    config = ModelConfig.from_hf(hf_model.config)
    inner = hf_model.config.intermediate_size
    for name, n in (("query heads", config.heads), ("KV heads", config.kv_heads),
                    ("MLP neurons", inner)):
        if n % size:
            raise ValueError(f"cannot split {n} {name} over {size} GPUs")
    for layer in hf_model.model.layers:
        for part, names, dim in ((layer.self_attn, ("q_proj", "k_proj", "v_proj"), 0),
                                 (layer.self_attn, ("o_proj",), 1),
                                 (layer.mlp, ("gate_proj", "up_proj"), 0),
                                 (layer.mlp, ("down_proj",), 1)):
            for name in names:
                setattr(part, name, _share(getattr(part, name), rank, size, dim))
    return replace(config, heads=config.heads // size, kv_heads=config.kv_heads // size)
