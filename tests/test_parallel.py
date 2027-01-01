"""Splits tiny models over two CPU processes and compares them with Hugging Face."""
import os
import sys
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from transformers import LlamaConfig, LlamaForCausalLM

from runtime import parallel
from runtime.engine import Engine, generate
from runtime.reference import reference_decode
from runtime.server import ModelBackend, Server, State
from tests.test_engine import COMMON, layer_check, tiny
from tools.layers import first_failure


def make(family):
    if family == "qwen2":
        return tiny("qwen2")
    torch.manual_seed(0)
    return LlamaForCausalLM(LlamaConfig(hidden_size=256, num_attention_heads=8, head_dim=32,
                                        num_key_value_heads=2, **COMMON)).eval()


def split(folder, family, rank, dtype, reduce=parallel.all_reduce, pages=64):
    model, config = parallel.load_share(os.path.join(folder, family), rank, 2, dtype, "cpu")
    return Engine(model, num_pages=pages, attention=reference_decode, kv_dtype=dtype,
                  config=config, reduce=reduce)


def check(rank, family, folder):
    model = make(family)
    torch.manual_seed(1)
    prompts = [torch.randint(0, 300, (n,)) for n in (3, 17, 40)]
    with torch.no_grad():
        want = torch.stack([model.generate(p[None], max_new_tokens=12, min_new_tokens=12,
                                           do_sample=False)[0, len(p):] for p in prompts])
    engine = split(folder, family, rank, torch.float)
    whole = sum(p.numel() for p in model.model.layers.parameters())
    ours = sum(p.numel() for p in engine.model.model.layers.parameters())
    assert ours < 0.51 * whole, f"a share holds {ours} of {whole} weights"
    got, _ = generate(engine, prompts, 12)
    parallel.same_everywhere(got, "tokens")
    assert torch.equal(got, want), f"{family}: tokens differ from Hugging Face"

    rows = layer_check(model, split(folder, family, rank, torch.half), prompts[1:])
    assert first_failure(rows) is None, [r for r in rows if not r["ok"]][:3]
    if rank == 0:
        print(f"{family} on 2 processes: same tokens as Hugging Face, "
              f"all {len(rows)} parts within the limit")


def check_server(rank, folder):
    """Each process runs its own server. The same requests must give the same decisions."""
    def serve(pages, batch, prompts):
        engine = split(folder, "llama", rank, torch.float, pages=pages)
        server = Server(ModelBackend(engine), max_batch=batch, debug=True)
        requests = [server.submit(p, 10) for p in prompts]
        while server.step():
            pass
        assert all(r.state is State.FINISHED for r in requests), server.failure
        return [r.output for r in requests], server.preemptions

    prompts = [torch.randint(0, 300, (n,), generator=torch.Generator().manual_seed(n)).tolist()
               for n in (30, 9, 21, 14, 26)]
    want = [serve(16, 1, [p])[0][0] for p in prompts]
    got, preemptions = serve(4, 5, prompts)
    assert preemptions > 0 and got == want
    parallel.same_everywhere(torch.tensor(got + [[preemptions] * 10]), "the servers")
    if rank == 0:
        print(f"server on 2 processes: same tokens as running alone, with {preemptions} preemptions")


def check_missing_reduce(rank, folder):
    """Leave out one all-reduce, the MLP one of layer 1. The checker must name it."""
    calls = [0]

    def reduce(x):
        calls[0] += 1
        return x if (calls[0] - 1) % 8 == 3 else parallel.all_reduce(x)  # 4 layers, 2 each

    prompts = [torch.randint(0, 300, (n,), generator=torch.Generator().manual_seed(n)) for n in (20, 33)]
    bad = first_failure(layer_check(make("llama"), split(folder, "llama", rank, torch.half, reduce), prompts))
    assert bad == "1.mlp", f"expected 1.mlp, got {bad}"
    if rank == 0:
        print("a missing all-reduce is found in the right layer")


def worker(rank, folder):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{folder}/meet", rank=rank, world_size=2)
    check(rank, "qwen2", folder)
    check(rank, "llama", folder)
    check_missing_reduce(rank, folder)
    check_server(rank, folder)
    try:
        parallel.same_everywhere(torch.tensor(rank), "the ranks")
    except RuntimeError:
        pass
    else:
        raise AssertionError("same_everywhere missed a difference")
    parallel.stop()


def main():
    with tempfile.TemporaryDirectory() as folder:
        tiny("llama").save_pretrained(os.path.join(folder, "one KV head"))
        try:
            parallel.load_share(os.path.join(folder, "one KV head"), 0, 2, device="cpu")
        except ValueError as error:
            print("rejected:", error)
        else:
            raise AssertionError("split a single KV head")
        make("qwen2").save_pretrained(os.path.join(folder, "qwen2"))
        # Small files, so that the weights are spread over several of them.
        make("llama").save_pretrained(os.path.join(folder, "llama"), max_shard_size="1MB")
        assert len([f for f in os.listdir(os.path.join(folder, "llama")) if f.endswith("safetensors")]) > 1
        mp.spawn(worker, (folder,), nprocs=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
