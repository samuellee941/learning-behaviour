"""Configuration for instrumented training runs."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

GB = 1e9


@dataclass
class LBConfig:
    # --- identity / io -------------------------------------------------
    run_id: str = "pilot"
    train_data: str = "data/TinyStoriesV2-GPT4-train.bin"
    val_data: str = "data/TinyStoriesV2-GPT4-valid.bin"
    runs_root: str = "/scratch/midway3/samuellee/lb/runs"
    # directory whose current disk usage counts against `quota_gb`
    # (defaults to the parent of runs_root when empty)
    scratch_root: str = ""
    quota_gb: float = 95.0

    # --- model (CS336 A1 TinyStories shape) -----------------------------
    vocab_size: int = 10_000
    context_length: int = 256
    d_model: int = 512
    num_layers: int = 4
    num_heads: int = 16
    d_ff: int = 1344
    rope_theta: float = 10_000.0

    # --- optimisation ---------------------------------------------------
    batch_size: int = 128
    max_steps: int = 10_000
    max_lr: float = 2e-3
    min_lr: float = 2e-4
    warmup_steps: int = 400
    cosine_cycle_steps: int = 10_000
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.1  # applied to params with dim >= 2 only
    grad_clip: float = 1.0

    # --- seeds (independent by construction) -----------------------------
    init_seed: int = 0  # torch RNG; model construction only
    data_seed: int = 0  # numpy Generator; training batch sampling only
    val_seed: int = 1234  # numpy Generator; the fixed eval batches
    induction_seed: int = 4321  # numpy Generator; the fixed induction sequences
    sample_seed: int = 777  # per-weight sample indices; identical across runs

    # --- precision / determinism ------------------------------------------
    deterministic: bool = True  # torch.use_deterministic_algorithms
    allow_tf32: bool = False
    # "naive" = tinylm's own softmax(QK^T/sqrt(d))V (deterministic by construction)
    # "fused" = F.scaled_dot_product_attention (fast; backward may be non-deterministic)
    attention_impl: str = "naive"
    compile: bool = False
    device: str = "auto"

    # --- evaluation -------------------------------------------------------
    eval_interval: int = 100
    eval_batches: int = 40  # fixed set, identical at every eval
    final_full_eval: bool = True
    induction_seqs: int = 32
    induction_repeat_len: int = 128
    induction_attention: bool = True  # per-head attention score via q/k hooks

    # --- checkpointing -----------------------------------------------------
    checkpoint_interval: int = 1_000
    resume: str = ""
    # stop the loop early without resizing any array (emulates preemption; 0 = disabled)
    stop_after_steps: int = 0

    # --- recording ----------------------------------------------------------
    record: bool = True
    # inclusive (start, stop, every) segments; deduped and sorted
    snapshot_schedule: list[list[int]] = field(default_factory=lambda: [[0, 5_000, 10], [5_000, 10_000, 20]])
    accum_interval: int = 1_000  # cumulative accumulator dumps
    sample_per_tensor: int = 512
    spark_sigma: float = 3.0
    spark_ema_beta: float = 0.99
    spark_warmup: int = 100
    snapshot_inflight: int = 3  # pinned buffers / max async writes in flight

    # --- logging -------------------------------------------------------------
    log_interval: int = 10

    def snapshot_steps(self) -> list[int]:
        steps: set[int] = set()
        for start, stop, every in self.snapshot_schedule:
            if every <= 0:
                raise ValueError(f"snapshot schedule stride must be positive: {every}")
            steps.update(range(start, stop + 1, every))
        return sorted(s for s in steps if 0 <= s <= self.max_steps)

    def to_dict(self) -> dict:
        return asdict(self)


def load_config(path: str | Path | None = None, **overrides) -> LBConfig:
    values: dict = {}
    if path is not None:
        with open(path) as f:
            values.update(json.load(f))
    values.update({k: v for k, v in overrides.items() if v is not None})
    known = {f.name for f in fields(LBConfig)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    return LBConfig(**values)
