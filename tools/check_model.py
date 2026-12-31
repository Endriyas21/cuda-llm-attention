"""Checks our engine against Hugging Face: every layer, then the predicted tokens.

    python -m tools.check_model --model Qwen/Qwen2.5-0.5B
    python -m tools.check_model --model TinyLlama/TinyLlama-1.1B-Chat-v1.0

Split over two GPUs:
    torchrun --nproc-per-node 2 -m tools.check_model --model Qwen/Qwen2.5-0.5B --jit

A model too big for one GPU. Hugging Face spreads it over both GPUs and saves its tokens
first. Then only the tokens are compared, because fp32 does not fit for the layer check.
    python -m tools.check_model --model Qwen/Qwen2.5-7B --prompts 40 --save tokens.pt
    torchrun --nproc-per-node 2 -m tools.check_model --model Qwen/Qwen2.5-7B --prompts 40 --tokens tokens.pt --jit
"""
import argparse
import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, logging

from runtime import parallel
from runtime.engine import Engine, generate
from tools.layers import compare, first_failure, record_hf, record_ours, show

STARTS = ["The history of {} began", "A short story about {}:", "The most important fact about {} is",
          "How does {} work? The answer is", "Many people think that {}", "In the future, {} will",
          "To learn about {}, first", "The main problem with {} is", "Scientists who study {} found",
          "Here are three questions about {}:"]
TOPICS = ["the ocean", "bread", "the moon", "computers", "music", "coffee", "bridges", "mathematics",
          "rain", "football", "electricity", "language", "trees", "cities", "medicine", "airplanes",
          "money", "sleep", "volcanoes", "books"]


logging.set_verbosity_error()  # hide the same warning repeated for every prompt


def load(name, dtype):
    return AutoModelForCausalLM.from_pretrained(name, dtype=dtype).cuda().eval()


def split_engine(name, rank, size, **options):
    """An engine that holds only this GPU's share of the weights."""
    model, config = parallel.load_share(name, rank, size)
    return Engine(model, config=config, reduce=parallel.all_reduce, **options)


@torch.no_grad()
def hf_generate(model, prompts, new_tokens):
    """Greedy tokens from Hugging Face, one prompt at a time."""
    rows = []
    for ids in prompts:
        out = model.generate(ids[None], attention_mask=torch.ones_like(ids[None]),
                             max_new_tokens=new_tokens, min_new_tokens=new_tokens,
                             do_sample=False, repetition_penalty=1.0)
        rows.append(out[0, len(ids):])
    return torch.stack(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--prompts", type=int, default=200)
    parser.add_argument("--new-tokens", type=int, default=64)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--jit", action="store_true")
    parser.add_argument("--save", help="only save the Hugging Face tokens to this file")
    parser.add_argument("--tokens", help="compare with the tokens in this file")
    args = parser.parse_args()
    rank, size = parallel.start()
    say = print if rank == 0 else (lambda *a: None)

    run = {}
    if args.jit:
        from runtime import jit
        run["run"] = jit.run
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    texts = [s.format(t) for t in TOPICS for s in STARTS][:args.prompts]
    prompts = [tokenizer(t, return_tensors="pt").input_ids[0].cuda() for t in texts]
    if args.save:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.half, device_map="auto")
        torch.save(hf_generate(model.eval(), prompts, args.new_tokens).cpu(), args.save)
        print("saved", args.save)
        return 0
    model = None if args.tokens else load(args.model, torch.half)
    engine = split_engine(args.model, rank, size, **run) if size > 1 else Engine(model, **run)
    say(f"{size} GPU(s), each with", engine.config)

    theirs = (torch.load(args.tokens).cuda() if args.tokens
              else hf_generate(model, prompts, args.new_tokens))
    parallel.same_everywhere(theirs, "the Hugging Face tokens")
    ours = torch.cat([generate(engine, prompts[i:i + args.batch], args.new_tokens,
                               follow=theirs[i:i + args.batch])[0]
                      for i in range(0, len(prompts), args.batch)])
    parallel.same_everywhere(ours, "our tokens")
    # The first token comes from the prompt pass, which uses PyTorch attention.
    same = ours[:, 1:] == theirs[:, 1:]
    agreement = same.float().mean().item()
    say(f"next-token agreement: {agreement:.3%} "
          f"({int(same.sum())} of {same.numel()} decode steps)\n")

    say(f"GPU memory in use: {torch.cuda.memory_allocated() / 1e9:.2f} GB, "
        f"at most {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    if args.tokens:
        parallel.stop()
        return 0 if agreement >= 0.99 else 1

    # Layer check: 8 texts, the last 16 tokens of each through the decode kernel.
    texts = [torch.cat([p, t[:32]]) for p, t in zip(prompts[::25], theirs[::25])]
    floor = record_hf(model, texts, last=16)
    mine = record_ours(engine, texts, last=16)
    del engine
    model = None
    torch.cuda.empty_cache()
    truth = record_hf(load(args.model, torch.float), texts, last=16)
    rows = compare(truth, floor, mine)
    bad = first_failure(rows)
    parallel.stop()
    if rank:
        return 1 if bad or agreement < 0.99 else 0
    show(rows)
    print("\nlayer check:", "FAILED" if bad else f"all {len(rows)} parts passed")

    os.makedirs("results", exist_ok=True)
    path = f"results/check_{args.model.split('/')[-1]}{f'_{size}gpus' if size > 1 else ''}.json"
    with open(path, "w") as f:
        json.dump({"model": args.model, "gpu": torch.cuda.get_device_name(), "jit": args.jit,
                   "gpus": size,
                   "agreement": agreement, "steps": same.numel(), "layers": rows}, f, indent=2)
    print("saved", path)
    return 1 if bad or agreement < 0.99 else 0


if __name__ == "__main__":
    sys.exit(main())
