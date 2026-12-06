"""Print the projected disk use of a run for a given config.

uv run python scripts/estimate_storage.py configs/pilot.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from lb.config import GB, load_config
from lb.recorder import build_param_table, sample_indices
from lb.storage import check_quota, project_storage
from tinylm.model import TransformerLM


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--json", action="store_true", help="emit the projection as JSON")
    args = ap.parse_args()

    cfg = load_config(args.config)
    with torch.device("meta"):
        model = TransformerLM(
            cfg.vocab_size,
            cfg.context_length,
            cfg.d_model,
            cfg.num_layers,
            cfg.num_heads,
            cfg.d_ff,
            cfg.rope_theta,
        )
    table, n_params = build_param_table(model, cfg.num_layers)
    flat_idx, _ = sample_indices(table, cfg.sample_per_tensor, cfg.sample_seed)
    proj = project_storage(cfg, n_params, len(table), len(flat_idx))

    if args.json:
        print(json.dumps(proj, indent=2))
        return

    print(f"config          {args.config}")
    print(f"parameters      {n_params:,} in {len(table)} tensors")
    print(f"snapshots       {proj['n_snapshots']} rows")
    print(f"sampled weights {proj['n_sample']:,}")
    print()
    for name, nbytes in proj["items_bytes"].items():
        print(f"  {name:<24} {nbytes / GB:9.3f} GB")
    print(f"  {'TOTAL':<24} {proj['total_gb']:9.3f} GB")
    print()
    scratch = cfg.scratch_root or str(Path(cfg.runs_root).parent)
    _, msg = check_quota(cfg, proj, scratch)
    print(msg)


if __name__ == "__main__":
    main()
