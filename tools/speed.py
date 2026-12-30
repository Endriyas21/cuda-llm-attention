"""Decode speed of our engine: python -m tools.speed --model Qwen/Qwen2.5-0.5B --jit"""
import argparse

import torch
from transformers import AutoTokenizer

from runtime.engine import Engine, generate
from tools.check_model import STARTS, TOPICS, load


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--new-tokens", type=int, default=128)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--jit", action="store_true")
    parser.add_argument("--no-fused", action="store_true", help="use PyTorch operations instead")
    args = parser.parse_args()
    run = {}
    if args.jit:
        from runtime import jit
        run["run"] = jit.run
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    texts = [s.format(t) for t in TOPICS for s in STARTS]
    prompts = [tokenizer(texts[i % len(texts)], return_tensors="pt").input_ids[0].cuda()
               for i in range(args.batch)]
    engine = Engine(load(args.model, torch.half), fused=False if args.no_fused else None, **run)
    generate(engine, prompts, 8)  # warm up
    tokens, seconds = generate(engine, prompts, args.new_tokens)
    speed = args.batch * (args.new_tokens - 1) / seconds
    print(f"{args.model}: {speed:.0f} tokens/s, batch {args.batch}, {torch.cuda.get_device_name()}")
    print("example:", texts[0] + tokenizer.decode(tokens[0]))


if __name__ == "__main__":
    main()
