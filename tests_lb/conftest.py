from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lb.config import LBConfig

# The real TinyStories validation tokens, if available; otherwise a synthetic stand-in.
DEFAULT_VALID = Path.home() / "LLMs" / "transformer-from-scratch" / "data" / "TinyStoriesV2-GPT4-valid.bin"


@pytest.fixture(scope="session")
def token_file(tmp_path_factory) -> str:
    override = os.environ.get("LB_VALID_BIN")
    path = Path(override) if override else DEFAULT_VALID
    if path.exists():
        return str(path)
    synth = tmp_path_factory.mktemp("data") / "synthetic.bin"
    rng = np.random.default_rng(99)
    rng.integers(0, 10_000, size=2_000_000, dtype=np.uint16).tofile(synth)
    return str(synth)


def tiny_config(token_file: str, run_dir: Path, **overrides) -> LBConfig:
    """A CPU-sized version of the pilot shape: ~1.4M params, runs in a couple of seconds."""
    base = {
        "run_id": run_dir.name,
        "train_data": token_file,
        "val_data": token_file,
        "runs_root": str(run_dir.parent),
        "scratch_root": str(run_dir.parent),
        "quota_gb": 8.0,
        "vocab_size": 10_000,
        "context_length": 32,
        "d_model": 64,
        "num_layers": 2,
        "num_heads": 4,
        "d_ff": 128,
        "batch_size": 4,
        "max_steps": 40,
        "max_lr": 2e-3,
        "min_lr": 2e-4,
        "warmup_steps": 5,
        "cosine_cycle_steps": 40,
        "eval_interval": 20,
        "eval_batches": 2,
        "final_full_eval": False,
        "induction_seqs": 2,
        "induction_repeat_len": 8,
        "induction_attention": True,
        "checkpoint_interval": 20,
        "accum_interval": 20,
        "log_interval": 20,
        "snapshot_schedule": [[0, 20, 10], [20, 40, 20]],
        "sample_per_tensor": 64,
        "spark_warmup": 5,
        "device": "cpu",
    }
    base.update(overrides)
    return LBConfig(**base)


def read_index(run_dir: Path, name: str) -> dict:
    return json.loads((run_dir / name).read_text())


def load_f32(path: Path, shape: tuple[int, ...]) -> np.ndarray:
    return np.fromfile(path, dtype=np.float32).reshape(shape)
