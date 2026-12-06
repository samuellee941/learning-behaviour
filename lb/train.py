"""Instrumented training loop.

Derived from `tinylm/train.py`; the model, the AdamW update and the data pipeline are
unchanged, only observed. Recording never writes to a parameter, a gradient or an
optimiser state, and never draws from the data RNG, so `record=false` and `record=true`
produce bitwise-identical weights.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import fields
from pathlib import Path
from typing import ClassVar

import numpy as np
import torch

from lb.config import GB, LBConfig, load_config
from lb.data import fixed_batches, get_batch, sequential_batches
from lb.evals import (
    fixed_batch_loss,
    induction_score,
    induction_sequences,
    per_head_induction_attention,
    streaming_loss,
)
from lb.recorder import Recorder, build_param_table, sample_indices
from lb.storage import check_quota, project_storage
from tinylm.model import TransformerLM, cross_entropy
from tinylm.optim import AdamW, clip_grad_norm, cosine_schedule


class NullRecorder:
    """No-op stand-in used when `record=false`."""

    projection: ClassVar[dict] = {}

    def snapshot(self, step: int) -> None: ...
    def begin_step(self) -> None: ...
    def observe_grads(self) -> None: ...
    def observe_step(self, *a, **k) -> None: ...
    def dump_accumulators(self, *a, **k) -> None: ...
    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, state: dict) -> None: ...
    def flush(self) -> None: ...
    def close(self) -> None: ...


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def setup_precision(cfg: LBConfig) -> None:
    """fp32 weights and maths; no TF32; optionally bitwise-deterministic kernels."""
    torch.backends.cuda.matmul.allow_tf32 = cfg.allow_tf32
    torch.backends.cudnn.allow_tf32 = cfg.allow_tf32
    torch.set_float32_matmul_precision("high" if cfg.allow_tf32 else "highest")
    if cfg.deterministic:
        # read when the cuBLAS handle is created, i.e. at the first CUDA matmul
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)


def build_model(cfg: LBConfig, device: torch.device) -> TransformerLM:
    """Model construction is the ONLY consumer of `init_seed`."""
    torch.manual_seed(cfg.init_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.init_seed)
    return TransformerLM(
        cfg.vocab_size,
        cfg.context_length,
        cfg.d_model,
        cfg.num_layers,
        cfg.num_heads,
        cfg.d_ff,
        cfg.rope_theta,
        cfg.attention_impl == "fused",
        device=device,
        dtype=torch.float32,
    )


def build_optimizer(cfg: LBConfig, model: torch.nn.Module) -> AdamW:
    decay = [p for _, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for _, p in model.named_parameters() if p.dim() < 2]
    return AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg.max_lr,
        betas=(cfg.beta1, cfg.beta2),
        eps=cfg.eps,
    )


def rng_states(device: torch.device) -> dict:
    out = {"cpu": torch.get_rng_state()}
    if device.type == "cuda":
        out["cuda"] = torch.cuda.get_rng_state_all()
    return out


def restore_rng(state: dict, device: torch.device) -> None:
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda" and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path: Path, cfg, model, optimizer, recorder, step, data_rng, device) -> None:
    payload = {
        "config": cfg.to_dict(),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "data_rng": data_rng.bit_generator.state,
        "torch_rng": rng_states(device),
        "recorder": recorder.state_dict(),
    }
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def train(cfg: LBConfig, run_dir: str | Path | None = None) -> dict:
    setup_precision(cfg)
    device = pick_device(cfg.device)
    run_dir = Path(run_dir) if run_dir is not None else Path(cfg.runs_root) / cfg.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

    train_data = np.memmap(cfg.train_data, dtype=np.uint16, mode="r")
    val_data = np.memmap(cfg.val_data, dtype=np.uint16, mode="r")

    model = build_model(cfg, device)
    optimizer = build_optimizer(cfg, model)

    # independent data stream: its own Generator, never the global numpy RNG
    data_rng = np.random.default_rng(cfg.data_seed)

    # ---- storage guard, before anything large is allocated on disk ----------
    table, n_params = build_param_table(model, cfg.num_layers)
    flat_idx, _ = sample_indices(table, cfg.sample_per_tensor, cfg.sample_seed)
    projection = project_storage(cfg, n_params, len(table), len(flat_idx))
    scratch_root = cfg.scratch_root or str(Path(cfg.runs_root).parent)
    ok, msg = check_quota(cfg, projection, scratch_root)
    print(msg)
    for name, nbytes in projection["items_bytes"].items():
        print(f"  {name:<24} {nbytes / GB:8.3f} GB")
    if not ok:
        raise RuntimeError(msg)

    # ---- resume -------------------------------------------------------------
    start_step = 0
    ckpt_path = run_dir / "checkpoint.pt"
    resume_from = Path(cfg.resume) if cfg.resume else None
    if resume_from is not None:
        state = torch.load(resume_from, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_step = state["step"]
        data_rng.bit_generator.state = state["data_rng"]
        restore_rng(state["torch_rng"], device)

    recorder: Recorder | NullRecorder
    if cfg.record:
        recorder = Recorder(cfg, model, run_dir, device, resume=resume_from is not None)
        if resume_from is not None:
            recorder.load_state_dict(state["recorder"])
    else:
        recorder = NullRecorder()

    step_model = model
    if cfg.compile:
        step_model = torch.compile(model)

    print(
        f"device={device} params={model.num_parameters(False) / 1e6:.2f}M "
        f"non_embedding={model.num_parameters() / 1e6:.2f}M "
        f"train_tokens={len(train_data) / 1e6:.1f}M val_tokens={len(val_data) / 1e6:.2f}M"
    )

    # ---- fixed evaluation material -----------------------------------------
    eval_batches = fixed_batches(val_data, cfg.batch_size, cfg.context_length, cfg.eval_batches, cfg.val_seed)
    ind_seqs = induction_sequences(cfg.induction_seqs, cfg.induction_repeat_len, cfg.vocab_size, cfg.induction_seed)

    metrics_path = run_dir / "metrics.jsonl"
    evals_path = run_dir / "evals.jsonl"
    for path in (metrics_path, evals_path):
        kept = []
        if resume_from is not None and path.exists():
            kept = [ln for ln in path.read_text().splitlines() if ln and json.loads(ln)["step"] <= start_step]
        path.write_text("".join(ln + "\n" for ln in kept))

    def append(path: Path, record: dict) -> None:
        with open(path, "a") as f:
            f.write(json.dumps(record) + "\n")

    def run_eval(step: int, full: bool) -> dict:
        rec = {"step": step, "val_loss_fixed": fixed_batch_loss(model, eval_batches, device)}
        rec.update(induction_score(model, ind_seqs, device))
        if cfg.induction_attention:
            rec["induction_attention"] = per_head_induction_attention(model, ind_seqs, device)
        if full:
            loss, n_tok = streaming_loss(
                model, sequential_batches(val_data, cfg.batch_size, cfg.context_length), device
            )
            rec["val_loss_full"] = loss
            rec["val_tokens_full"] = n_tok
        append(evals_path, rec)
        return rec

    # ---- training -----------------------------------------------------------
    if start_step == 0:
        recorder.snapshot(0)

    tokens_per_step = cfg.batch_size * cfg.context_length
    t0 = time.perf_counter()
    done = start_step
    diverged = False
    last_eval: dict = {}
    for step in range(start_step, cfg.max_steps):
        done = step + 1
        lr = cosine_schedule(step, cfg.max_lr, cfg.min_lr, cfg.warmup_steps, cfg.cosine_cycle_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, y = get_batch(train_data, cfg.batch_size, cfg.context_length, device, data_rng)
        recorder.begin_step()
        loss = cross_entropy(step_model(x), y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        recorder.observe_grads()
        grad_norm = clip_grad_norm(model.parameters(), cfg.grad_clip)
        clip_factor = cfg.grad_clip / (grad_norm + 1e-6) if grad_norm > cfg.grad_clip else 1.0
        optimizer.step()

        loss_value = loss.detach().item()
        recorder.observe_step(done, optimizer, loss_value, lr, grad_norm, clip_factor)
        recorder.snapshot(done)

        if cfg.accum_interval > 0 and (done % cfg.accum_interval == 0 or done == cfg.max_steps):
            recorder.dump_accumulators(done, final=done == cfg.max_steps)

        if done % cfg.log_interval == 0 or done == cfg.max_steps:
            elapsed = time.perf_counter() - t0
            append(
                metrics_path,
                {
                    "step": done,
                    "tokens": done * tokens_per_step,
                    "lr": lr,
                    "train_loss": loss_value,
                    "grad_norm": grad_norm,
                    "elapsed_s": round(elapsed, 2),
                    "tokens_per_s": round((done - start_step) * tokens_per_step / max(elapsed, 1e-9)),
                },
            )
            if not math.isfinite(loss_value) or loss_value > 20:
                diverged = True
                print(f"diverged at step {done}, stopping")
                break

        if done % cfg.eval_interval == 0 or done == cfg.max_steps:
            last_eval = run_eval(done, full=cfg.final_full_eval and done == cfg.max_steps)
            print(
                f"step {done:>6} | loss {loss_value:.4f} | val {last_eval['val_loss_fixed']:.4f} | "
                f"ind {last_eval['induction_score']:+.4f} | lr {lr:.2e} | gnorm {grad_norm:.2f}"
            )

        if done % cfg.checkpoint_interval == 0 or done == cfg.max_steps:
            recorder.flush()
            save_checkpoint(ckpt_path, cfg, model, optimizer, recorder, done, data_rng, device)

        if cfg.stop_after_steps and done >= cfg.stop_after_steps:
            print(f"stopping early at step {done} (stop_after_steps)")
            break

    recorder.close()
    summary = {
        "run_id": cfg.run_id,
        "steps": done,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "diverged": diverged,
        "projection_gb": projection["total_gb"],
        **{k: v for k, v in last_eval.items() if k in {"val_loss_fixed", "val_loss_full", "induction_score"}},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def parse_args() -> tuple[LBConfig, str | None]:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--run-dir", default=None)
    for f in fields(LBConfig):
        if f.type in {"bool", bool}:
            parser.add_argument(f"--{f.name.replace('_', '-')}", type=lambda s: s.lower() in {"1", "true", "yes"})
        elif f.type in {"int", int}:
            parser.add_argument(f"--{f.name.replace('_', '-')}", type=int)
        elif f.type in {"float", float}:
            parser.add_argument(f"--{f.name.replace('_', '-')}", type=float)
        elif f.type in {"str", str}:
            parser.add_argument(f"--{f.name.replace('_', '-')}", type=str)
    args = parser.parse_args()
    overrides = {k: v for k, v in vars(args).items() if k not in {"config", "run_dir"} and v is not None}
    return load_config(args.config, **overrides), args.run_dir


if __name__ == "__main__":
    cfg, rd = parse_args()
    print(json.dumps(train(cfg, rd), indent=2))
