"""Disk-use projection and the pre-run storage guard."""

from __future__ import annotations

import os
from pathlib import Path

from lb.config import GB, LBConfig

F32 = 4


def dir_bytes(path: str | os.PathLike) -> int:
    """Recursive apparent size of a directory tree (0 if it does not exist)."""
    root = Path(path)
    if not root.exists():
        return 0
    total = 0
    stack = [root]
    while stack:
        d = stack.pop()
        try:
            with os.scandir(d) as it:
                for entry in it:
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(Path(entry.path))
                    elif entry.is_file(follow_symlinks=False):
                        total += entry.stat(follow_symlinks=False).st_size
        except PermissionError:
            continue
    return total


def project_storage(cfg: LBConfig, n_params: int, n_tensors: int, n_sample: int) -> dict:
    """Projected bytes for each recorded artefact of a run."""
    n_snap = len(cfg.snapshot_steps())
    n_accum_dumps = cfg.max_steps // cfg.accum_interval if cfg.accum_interval > 0 else 0

    items = {
        "snapshots.f32": n_snap * n_params * F32,
        "tensor_stats.f32": cfg.max_steps * n_tensors * N_TENSOR_COLS * F32,
        "step_stats.f32": cfg.max_steps * N_STEP_COLS * F32,
        "accum/accum_step*.f32": n_accum_dumps * 3 * n_params * F32,
        "accum/accum_final.f32": 2 * n_params * F32,
        "sample.f32": cfg.max_steps * 4 * n_sample * F32,
        # model + optimiser (2x) + recorder flat state (7x), written atomically (x2 transient)
        "checkpoint.pt": 2 * (10 * n_params * F32),
        "evals.jsonl + indices": 5_000_000,
    }
    if not cfg.record:
        for k in list(items):
            if k != "checkpoint.pt":
                items[k] = 0
    total = sum(items.values())
    return {
        "n_params": n_params,
        "n_tensors": n_tensors,
        "n_sample": n_sample,
        "n_snapshots": n_snap,
        "items_bytes": items,
        "total_bytes": total,
        "total_gb": total / GB,
    }


N_TENSOR_COLS = 6
N_STEP_COLS = 4

TENSOR_COLUMNS = [
    "theta_norm",  # ||theta|| before the step (i.e. theta_{t-1})
    "grad_norm",  # ||g||, raw gradient BEFORE clipping
    "u_norm",  # ||u||, Adam normalised step  (lr_factor * m / (sqrt(v) + eps))
    "dtheta_norm",  # ||theta_after - theta_before||
    "cos_dtheta_prev",  # cos(dtheta_t, dtheta_{t-1}); NaN on the first recorded step
    "spark_frac",  # share of weights with |dtheta| > sigma * running RMS(dtheta); NaN while warming up
]

STEP_COLUMNS = ["loss", "lr", "grad_norm_preclip", "clip_factor"]

SAMPLE_ROWS = ["theta", "g", "u", "dtheta"]  # theta is theta BEFORE the step


def conventions(cfg: LBConfig) -> dict:
    """Human-readable statement of the recording conventions.

    Strings only: embedded verbatim in every sidecar JSON the recorder writes, so that a
    reader of the artefacts never has to consult the source to interpret them.
    """
    return {
        "row_indexing": (
            "Row t-1 of every per-step array describes step t (t counted from 1): the tuple "
            "(theta_{t-1} = the weights BEFORE the step, g_t, u_t, dtheta_t = theta_t - theta_{t-1})."
        ),
        "g": (
            "g = the raw gradient, BEFORE gradient clipping. The clip_factor column of step_stats is "
            f"grad_clip / (pre-clip global grad norm + 1e-6) when clipping is active "
            f"(i.e. when the pre-clip norm exceeds grad_clip = {cfg.grad_clip}), and exactly 1.0 otherwise."
        ),
        "u": (
            "u = sqrt(1 - beta2**t) / (1 - beta1**t) * m_t / (sqrt(v_t) + eps): Adam's step divided by the "
            "learning rate, EXCLUDING weight decay. Recomputed from the optimiser state after the update."
        ),
        "dtheta": (
            "dtheta = theta_t - theta_{t-1}, the actual movement of the weight, INCLUDING weight decay and "
            "the effect of gradient clipping."
        ),
        "roles": (
            "role tags on each tensor: 'write' = writes to the residual stream "
            "(token_embeddings, attn.output_proj, ffn.w2); 'read' = reads from it "
            "(attn.q_proj, attn.k_proj, attn.v_proj, ffn.w1, ffn.w3, lm_head); 'norm' = RMSNorm gains."
        ),
        "spark": (
            f"A spark is |dtheta| > {cfg.spark_sigma} x the running RMS of that individual weight's dtheta, "
            f"where the running RMS is the bias-corrected EMA of dtheta^2 (beta = {cfg.spark_ema_beta}, the "
            "current step included in the EMA before the test). Sparks are counted only after "
            f"spark_warmup = {cfg.spark_warmup} steps; spark_frac is NaN on every earlier row."
        ),
        "cos_dtheta_prev": (
            "cos_dtheta_prev is NaN for rows 0 and 1: row 0 has no previous dtheta, and step 1 has lr = 0 "
            "under tinylm's warmup schedule, so dtheta_1 = 0 and the cosine at row 1 is undefined."
        ),
    }


def check_quota(cfg: LBConfig, projection: dict, scratch_root: str | os.PathLike) -> tuple[bool, str]:
    used = dir_bytes(scratch_root)
    projected = projection["total_bytes"]
    limit = cfg.quota_gb * GB
    ok = used + projected <= limit
    msg = (
        f"storage projection: run {projected / GB:.2f} GB + current {used / GB:.2f} GB "
        f"= {(used + projected) / GB:.2f} GB against quota {cfg.quota_gb:.1f} GB "
        f"({'OK' if ok else 'ABORT'})"
    )
    return ok, msg
