"""Tensor parallelism: every GPU holds a share of each layer's weights.

    q, k, v, gate and up projections   split by output, so each GPU gets whole heads
    o and down projections             split by input. Each GPU gets a partial result,
                                       and an all-reduce adds the partial results.
    embedding, norms and lm_head       every GPU has a full copy

So one layer needs two all-reduces, and all GPUs have the same hidden state after each.
Start one process per GPU with torchrun.

On GPUs the all-reduce calls NCCL directly. torch.distributed does more bookkeeping per
call, and a decode step makes so many calls that Python time counts.
"""
import ctypes
import json
import os
from dataclasses import replace

import torch
import torch.distributed as dist
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM

from runtime.config import ModelConfig


_nccl = None  # the DirectReduce of this process, if it has one


class _UniqueId(ctypes.Structure):
    _fields_ = [("data", ctypes.c_char * 128)]


class DirectReduce:
    """Calls NCCL without torch.distributed. fp16 sums only, in the order PyTorch runs its work."""

    HALF, SUM = 6, 0  # ncclFloat16 and ncclSum in nccl.h

    def __init__(self, rank, size):
        self.lib = lib = ctypes.CDLL("libnccl.so.2")  # PyTorch has loaded it already
        lib.ncclGetErrorString.restype = ctypes.c_char_p
        lib.ncclCommInitRank.argtypes = [ctypes.c_void_p, ctypes.c_int, _UniqueId, ctypes.c_int]
        lib.ncclAllReduce.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                      ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        # Process 0 makes an id and sends it to the others, so that they find each other.
        unique = _UniqueId()
        if rank == 0:
            self.check(lib.ncclGetUniqueId(ctypes.byref(unique)))
        shared = torch.frombuffer(bytearray(bytes(unique)), dtype=torch.uint8).cuda()
        dist.broadcast(shared, 0)
        unique = _UniqueId.from_buffer_copy(bytes(shared.cpu().tolist()))
        self.comm = ctypes.c_void_p()
        self.check(lib.ncclCommInitRank(ctypes.byref(self.comm), size, unique, rank))
        self.stream = torch.cuda.current_stream().cuda_stream

    def check(self, code):
        if code:
            raise RuntimeError(f"NCCL: {self.lib.ncclGetErrorString(code).decode()}")

    def __call__(self, x):
        if x.dtype != torch.half or not x.is_contiguous():
            raise ValueError("DirectReduce needs a contiguous fp16 tensor")
        p = x.data_ptr()
        self.check(self.lib.ncclAllReduce(p, p, x.numel(), self.HALF, self.SUM, self.comm, self.stream))
        return x


def start():
    """Connects the processes that torchrun started. Returns (rank, number of processes)."""
    size = int(os.environ.get("WORLD_SIZE", 1))
    if size == 1:
        return 0, 1
    gpu = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(gpu)
    dist.init_process_group("nccl", device_id=torch.device("cuda", gpu))
    global _nccl
    _nccl = DirectReduce(dist.get_rank(), size)
    return dist.get_rank(), size


def stop():
    if dist.is_initialized():
        dist.destroy_process_group()


def torch_all_reduce(x):
    """Adds x over all processes, in place, with torch.distributed."""
    dist.all_reduce(x)
    return x


def all_reduce(x):
    """The same, with a direct NCCL call where that is possible."""
    if _nccl is not None and x.dtype == torch.half:
        return _nccl(x)
    return torch_all_reduce(x)


def same_everywhere(x, what):
    """Raises an error if x differs between the processes."""
    if not dist.is_initialized():
        return
    first = x.clone()
    dist.broadcast(first, 0)
    differs = torch.tensor(int(not torch.equal(first, x)), device=x.device)
    if all_reduce(differs).item():
        raise RuntimeError(f"{what} are not the same on every GPU")


# Which side of each weight matrix is split. 0: outputs, 1: inputs.
SPLIT = {"self_attn.q_proj": 0, "self_attn.k_proj": 0, "self_attn.v_proj": 0, "self_attn.o_proj": 1,
         "mlp.gate_proj": 0, "mlp.up_proj": 0, "mlp.down_proj": 1}


def share_of(config, inner, size):
    """The config of one share. inner is the number of MLP neurons."""
    for name, n in (("query heads", config.heads), ("KV heads", config.kv_heads),
                    ("MLP neurons", inner)):
        if n % size:
            raise ValueError(f"cannot split {n} {name} over {size} GPUs")
    return replace(config, heads=config.heads // size, kv_heads=config.kv_heads // size)


def _files(name):
    """Where each weight of a model is: {weight name: file}. name is a folder or a model id."""
    folder = name if os.path.isdir(name) else snapshot_download(
        name, allow_patterns=["*.json", "*.safetensors"])
    index = os.path.join(folder, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            return {k: os.path.join(folder, v) for k, v in json.load(f)["weight_map"].items()}
    path = os.path.join(folder, "model.safetensors")
    with safe_open(path, "pt") as f:
        return {k: path for k in f.keys()}


def load_share(name, rank, size, dtype=torch.half, device="cuda"):
    """Loads only this process's share of a model. Returns (model, config of the share).

    The full model never exists in memory, so it may be bigger than one GPU.
    """
    hf_config = AutoConfig.from_pretrained(name)
    config = share_of(ModelConfig.from_hf(hf_config), hf_config.intermediate_size, size)
    with torch.device("meta"):  # the shapes only, no memory
        model = AutoModelForCausalLM.from_config(hf_config).eval()
    model.model.rotary_emb = None  # the engine has its own rotary embedding
    where = _files(name)
    if hf_config.tie_word_embeddings:
        where.pop("lm_head.weight", None)
    opened = {path: safe_open(path, "pt") for path in set(where.values())}
    for key, path in where.items():
        module_name, kind = key.rsplit(".", 1)
        dim = next((d for part, d in SPLIT.items() if module_name.endswith(part)), None)
        if dim == 1 and kind == "bias":
            raise ValueError("a bias on a layer split by input would be added once per GPU")
        part = opened[path].get_slice(key)
        if dim is None:
            weight = part[:]
        else:
            n = part.get_shape()[dim] // size
            mine = slice(rank * n, (rank + 1) * n)
            weight = part[:, mine] if dim else part[mine]
        module = model.get_submodule(module_name)
        weight = weight.to(device=device, dtype=dtype)
        setattr(module, kind, torch.nn.Parameter(weight, requires_grad=False))
        if dim is not None and kind == "weight":
            module.out_features, module.in_features = weight.shape
    if hf_config.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight
    left = [k for k, p in model.named_parameters() if p.is_meta]
    if left:
        raise ValueError(f"the files do not hold these weights: {left[:3]}")
    return model, config
