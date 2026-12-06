"""Measure bitwise determinism and speed of a training configuration.

Runs the same short training twice and reports `max |delta theta|` between the two
final weight vectors, plus the wall-clock time. Use it on the GPU to pick between
`attention_impl=naive|fused` and `compile=true|false`:

    uv run python scripts/determinism_check.py configs/pilot.json --steps 100 \
        --out /scratch/midway3/samuellee/lb/runs/_detcheck --attention-impl fused --compile true

The pilot defaults (`naive`, no compile) are deterministic by construction but untested
on CUDA; this script is how brief 04 upgrades them if a faster option is also bitwise
deterministic (or within ~2x speed, in which case record the divergence it prints).
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from lb.config import load_config
from lb.train import train


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--out", required=True, help="scratch directory for the two probe runs")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--attention-impl", default=None, choices=["naive", "fused"])
    ap.add_argument("--compile", default=None, choices=["true", "false"])
    ap.add_argument("--deterministic", default=None, choices=["true", "false"])
    ap.add_argument("--record", default="false", choices=["true", "false"])
    args = ap.parse_args()

    overrides: dict = {"max_steps": args.steps, "checkpoint_interval": args.steps}
    overrides["record"] = args.record == "true"
    if args.attention_impl:
        overrides["attention_impl"] = args.attention_impl
    if args.compile:
        overrides["compile"] = args.compile == "true"
    if args.deterministic:
        overrides["deterministic"] = args.deterministic == "true"

    out = Path(args.out)
    elapsed = []
    weights = []
    for i in (0, 1):
        run_dir = out / f"probe{i}"
        shutil.rmtree(run_dir, ignore_errors=True)
        cfg = load_config(args.config, **overrides)
        cfg.scratch_root = str(out)
        t0 = time.perf_counter()
        train(cfg, run_dir)
        elapsed.append(time.perf_counter() - t0)
        state = torch.load(run_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
        weights.append({k: v.float() for k, v in state["model"].items()})

    max_abs = 0.0
    worst = ""
    for name in weights[0]:
        d = (weights[0][name] - weights[1][name]).abs().max().item()
        if d > max_abs:
            max_abs, worst = d, name
    print()
    print(f"steps                {args.steps}")
    print(f"attention_impl       {overrides.get('attention_impl', 'from config')}")
    print(f"compile              {overrides.get('compile', 'from config')}")
    print(f"wall clock           {elapsed[0]:.1f}s, {elapsed[1]:.1f}s")
    print(f"max |delta theta|    {max_abs:.3e}" + (f"  (worst tensor: {worst})" if max_abs else ""))
    print(f"bitwise identical    {max_abs == 0.0}")


if __name__ == "__main__":
    main()
