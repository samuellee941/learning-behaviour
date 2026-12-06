"""Verify a recorded snapshot row against a torch.save'd checkpoint, bitwise.

    python cluster/check_snapshot.py <run_dir> --row 2 --step 20

Rebuilds the flat parameter vector from `checkpoint.pt`'s `model` state_dict using the
name/offset/numel table in `snapshots_index.json`, and compares it byte for byte with
row `--row` of `snapshots.f32`. Exit 1 on any mismatch. Used by the pilot preflight to
confirm the pinned-buffer async snapshot writer behaves on CUDA as it does on CPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--row", type=int, required=True)
    ap.add_argument("--step", type=int, required=True)
    args = ap.parse_args()

    run = Path(args.run_dir)
    index = json.loads((run / "snapshots_index.json").read_text())
    n_params = index["n_params"]
    steps = index["steps"]

    if args.row >= len(steps) or steps[args.row] != args.step:
        sys.exit(f"FAIL: snapshot row {args.row} is step {steps[args.row:args.row + 1]}, expected {args.step}")

    state = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=False)
    if state["step"] != args.step:
        sys.exit(f"FAIL: checkpoint is at step {state['step']}, expected {args.step}")
    model = state["model"]

    flat = np.empty(n_params, dtype=np.float32)
    for t in index["tensors"]:
        if t["name"] not in model:
            sys.exit(f"FAIL: {t['name']} missing from the checkpoint state_dict")
        v = model[t["name"]]
        if v.dtype is not torch.float32:
            sys.exit(f"FAIL: {t['name']} is {v.dtype}, expected float32")
        flat[t["offset"] : t["offset"] + t["numel"]] = v.detach().reshape(-1).numpy()

    snaps = np.memmap(run / "snapshots.f32", dtype=np.float32, mode="r").reshape(len(steps), n_params)
    row = np.asarray(snaps[args.row])

    if row.tobytes() != flat.tobytes():
        bad = int(np.count_nonzero(row != flat))
        worst = float(np.abs(row.astype(np.float64) - flat.astype(np.float64)).max())
        sys.exit(
            f"FAIL: snapshot row {args.row} (step {args.step}) differs from the checkpoint: "
            f"{bad}/{n_params} elements, max |diff| = {worst:.3e}"
        )

    print(f"OK: snapshot row {args.row} (step {args.step}) is bitwise equal to checkpoint.pt ({n_params} params)")


if __name__ == "__main__":
    main()
