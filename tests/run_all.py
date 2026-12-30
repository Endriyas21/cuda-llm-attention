"""Runs every test: python -m tests.run_all. GPU tests are skipped if there is no GPU."""
import subprocess
import sys

import torch

CPU = [["tests.test_kv_cache"], ["tests.test_engine"], ["tests.test_parallel"]]
GPU = [["tests.test_attention"], ["tests.test_decode", "--all"], ["tests.test_fused"]]


def main():
    has_gpu = torch.cuda.is_available()
    failed = []
    for test in CPU + (GPU if has_gpu else []):
        print(f"\n== {' '.join(test)}", flush=True)
        if subprocess.run([sys.executable, "-m", *test]).returncode:
            failed.append(test[0])
    if not has_gpu:
        print("\nskipped (no GPU):", ", ".join(t[0] for t in GPU))
    print("\nFAILED: " + ", ".join(failed) if failed else "\nall tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
