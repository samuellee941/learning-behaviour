from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch

from tinylm.data import get_batch, load_checkpoint, save_checkpoint
from tinylm.model import TransformerLM, cross_entropy
from tinylm.optim import AdamW, clip_grad_norm, cosine_schedule


@dataclass
class TrainConfig:
    name: str = "tinystories"
    train_data: str = "data/TinyStoriesV2-GPT4-train.bin"
    val_data: str = "data/TinyStoriesV2-GPT4-valid.bin"
    out_dir: str = "runs"
    vocab_size: int = 10_000
    context_length: int = 256
    d_model: int = 512
    num_layers: int = 4
    num_heads: int = 16
    d_ff: int = 1344
    rope_theta: float = 10_000.0
    fused_attention: bool = True
    batch_size: int = 32
    max_steps: int = 5_000
    max_lr: float = 1e-3
    min_lr: float = 1e-4
    warmup_steps: int = 200
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    grad_clip: float = 1.0
    eval_interval: int = 250
    eval_batches: int = 20
    final_eval_batches: int = 200
    log_interval: int = 10
    checkpoint_interval: int = 1_000
    device: str = "auto"
    compile: bool = True
    seed: int = 0
    resume: str = ""


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def evaluate(model: torch.nn.Module, data: np.ndarray, cfg: TrainConfig, device: torch.device, batches: int) -> float:
    model.eval()
    losses = []
    for _ in range(batches):
        x, y = get_batch(data, cfg.batch_size, cfg.context_length, device)
        losses.append(cross_entropy(model(x), y).item())
    model.train()
    return float(np.mean(losses))


def train(cfg: TrainConfig) -> dict:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = pick_device(cfg.device)
    run_dir = Path(cfg.out_dir) / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.json", "w") as f:
        json.dump(asdict(cfg), f, indent=2)

    train_data = np.memmap(cfg.train_data, dtype=np.uint16, mode="r")
    val_data = np.memmap(cfg.val_data, dtype=np.uint16, mode="r")

    model = TransformerLM(
        cfg.vocab_size,
        cfg.context_length,
        cfg.d_model,
        cfg.num_layers,
        cfg.num_heads,
        cfg.d_ff,
        cfg.rope_theta,
        cfg.fused_attention,
    ).to(device)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    optimizer = AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg.max_lr,
        betas=(cfg.beta1, cfg.beta2),
        eps=cfg.eps,
    )
    start_step = load_checkpoint(cfg.resume, model, optimizer) if cfg.resume else 0

    step_model = model
    if cfg.compile:
        step_model = torch.compile(model, backend="aot_eager" if device.type == "mps" else "inductor")

    print(
        f"device={device} params={model.num_parameters(False) / 1e6:.2f}M "
        f"non_embedding={model.num_parameters() / 1e6:.2f}M train_tokens={len(train_data) / 1e6:.1f}M"
    )

    metrics_path = run_dir / "metrics.jsonl"
    kept = []
    if cfg.resume and metrics_path.exists():
        kept = [line for line in metrics_path.read_text().splitlines() if json.loads(line)["step"] <= start_step]
    metrics_path.write_text("".join(line + "\n" for line in kept))

    def log(record: dict) -> None:
        with open(metrics_path, "a") as f:
            f.write(json.dumps(record) + "\n")

    tokens_per_step = cfg.batch_size * cfg.context_length
    elapsed = json.loads(kept[-1])["elapsed_s"] if kept else 0.0
    window_start = time.perf_counter()
    window_loss = 0.0
    window_steps = 0
    diverged = False
    for step in range(start_step, cfg.max_steps):
        lr = cosine_schedule(step, cfg.max_lr, cfg.min_lr, cfg.warmup_steps, cfg.max_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, y = get_batch(train_data, cfg.batch_size, cfg.context_length, device)
        loss = cross_entropy(step_model(x), y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = clip_grad_norm(model.parameters(), cfg.grad_clip)
        optimizer.step()

        window_loss += loss.item()
        window_steps += 1
        done = step + 1
        if done % cfg.log_interval == 0 or done == cfg.max_steps:
            sync(device)
            now = time.perf_counter()
            elapsed += now - window_start
            train_loss = window_loss / window_steps
            record = {
                "step": done,
                "tokens": done * tokens_per_step,
                "lr": lr,
                "train_loss": train_loss,
                "grad_norm": grad_norm,
                "elapsed_s": round(elapsed, 2),
                "tokens_per_s": round(window_steps * tokens_per_step / (now - window_start)),
            }
            if done % cfg.eval_interval == 0 or done == cfg.max_steps:
                batches = cfg.final_eval_batches if done == cfg.max_steps else cfg.eval_batches
                record["val_loss"] = evaluate(model, val_data, cfg, device, batches)
            log(record)
            val_str = f"{record['val_loss']:.4f}" if "val_loss" in record else "-"
            print(
                f"step {done:>6} | loss {train_loss:.4f} | val {val_str:>6} | "
                f"lr {lr:.2e} | gnorm {grad_norm:.2f} | {record['tokens_per_s']} tok/s | {elapsed / 60:.1f} min"
            )
            window_loss = 0.0
            window_steps = 0
            if not math.isfinite(train_loss) or train_loss > 20:
                diverged = True
                print("diverged, stopping")
                break
            window_start = time.perf_counter()
        if done % cfg.checkpoint_interval == 0 or done == cfg.max_steps:
            save_checkpoint(model, optimizer, done, run_dir / "checkpoint.pt", config=asdict(cfg))

    summary = {"name": cfg.name, "steps": done, "elapsed_s": round(elapsed, 1), "diverged": diverged}
    if not diverged:
        summary["final_val_loss"] = record.get("val_loss")
    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    for field in fields(TrainConfig):
        kind = field.type if isinstance(field.type, type) else eval(field.type)
        if kind is bool:
            parser.add_argument(f"--{field.name.replace('_', '-')}", type=lambda s: s.lower() in {"1", "true", "yes"})
        else:
            parser.add_argument(f"--{field.name.replace('_', '-')}", type=kind)
    args = parser.parse_args()
    values = {}
    if args.config:
        with open(args.config) as f:
            values.update(json.load(f))
    values.update({k: v for k, v in vars(args).items() if k != "config" and v is not None})
    return TrainConfig(**values)


if __name__ == "__main__":
    print(json.dumps(train(parse_args()), indent=2))
