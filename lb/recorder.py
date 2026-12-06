"""Recording of per-weight learning behaviour during training.

Definitions, per weight and per step t (t counted from 1):

  g      raw gradient, BEFORE gradient clipping
  u      Adam's normalised step, `lr_factor_t * m_t / (sqrt(v_t) + eps)`, i.e. the update
         divided by lr, excluding weight decay, with
         `lr_factor_t = sqrt(1 - beta2**t) / (1 - beta1**t)`
  dtheta theta_after - theta_before: the actual movement, including weight decay and the
         effect of gradient clipping

Row `t - 1` of every per-step array describes step `t`, i.e. the tuple
(theta_{t-1}, g_t, u_t, dtheta_t).

Artefacts written under the run directory:

  snapshots.f32          [n_snap, P]              fp32 flat parameters at scheduled steps
  snapshots_index.json   schedule + per-tensor name/shape/offset/numel/layer/component/role
  tensor_stats.f32       [max_steps, n_tensors, 6]
  step_stats.f32         [max_steps, 4]
  stats_index.json       column names for the two above
  sample.f32             [max_steps, 4, n_sample]  theta, g, u, dtheta for fixed weights
  sample_index.json      flat index, tensor, coordinates for each sampled weight
  accum/accum_step*.f32  [3, P]  cumulative sum|dtheta|, sum|g|, spark count
  accum/accum_final.f32  [2, P]  cumulative sum dtheta^2, sum g^2
"""

from __future__ import annotations

import json
import queue
import threading
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from lb.config import LBConfig
from lb.storage import (
    N_STEP_COLS,
    N_TENSOR_COLS,
    SAMPLE_ROWS,
    STEP_COLUMNS,
    TENSOR_COLUMNS,
    conventions,
    project_storage,
)

WRITE_ROLE = {"token_embeddings", "output_proj", "w2"}
READ_ROLE = {"q_proj", "k_proj", "v_proj", "w1", "w3", "lm_head"}


def classify(name: str, num_layers: int) -> dict:
    """Map a parameter name onto (layer, component, role).

    Naming confirmed against `tinylm/model.py`: SwiGLU uses `w1` (d_model->d_ff, read),
    `w2` (d_ff->d_model, the output projection, write) and `w3` (d_model->d_ff, read).
    """
    parts = name.split(".")
    if parts[0] == "layers":
        layer = int(parts[1])
        component = ".".join(parts[2:-1])  # strip the trailing ".weight"
        leaf = parts[-2]
    else:
        layer = -1
        component = ".".join(parts[:-1])
        leaf = parts[-2] if len(parts) > 1 else parts[0]

    if leaf in {"ln1", "ln2", "ln_final"}:
        role = "norm"
    elif leaf in WRITE_ROLE:
        role = "write"
    elif leaf in READ_ROLE:
        role = "read"
    else:
        raise ValueError(f"unclassified parameter {name!r}")
    return {"layer": layer, "component": component, "role": role}


def build_param_table(model: torch.nn.Module, num_layers: int) -> tuple[list[dict], int]:
    table, offset = [], 0
    for name, p in model.named_parameters():
        info = classify(name, num_layers)
        table.append(
            {
                "name": name,
                "shape": list(p.shape),
                "offset": offset,
                "numel": p.numel(),
                **info,
            }
        )
        offset += p.numel()
    return table, offset


def sample_indices(table: list[dict], per_tensor: int, seed: int) -> tuple[np.ndarray, list[dict]]:
    """Fixed per-tensor sample of scalar weights. Identical across runs for a given shape."""
    flat, meta = [], []
    for i, t in enumerate(table):
        n = t["numel"]
        k = min(per_tensor, n)
        rng = np.random.default_rng([seed, i])
        local = np.sort(rng.choice(n, size=k, replace=False)).astype(np.int64)
        coords = np.stack(np.unravel_index(local, tuple(t["shape"])), axis=-1)
        flat.append(local + t["offset"])
        meta.append(
            {
                "name": t["name"],
                "tensor_index": i,
                "local_indices": local.tolist(),
                "coords": coords.tolist(),
            }
        )
    return np.concatenate(flat), meta


def open_memmap(path: Path, shape: tuple[int, ...], resume: bool) -> np.memmap:
    nbytes = int(np.prod(shape)) * 4
    if not (resume and path.exists() and path.stat().st_size == nbytes):
        with open(path, "wb") as f:
            f.truncate(nbytes)
    return np.memmap(path, dtype=np.float32, mode="r+", shape=shape)


class SnapshotWriter:
    """GPU -> pinned CPU buffer -> background thread -> memmap, at most `inflight` in flight."""

    def __init__(self, path: Path, n_rows: int, n_params: int, device: torch.device, inflight: int, resume: bool):
        self.mm = open_memmap(path, (n_rows, n_params), resume)
        self.free: queue.Queue[Tensor] = queue.Queue()
        self.work: queue.Queue = queue.Queue()
        self.error: Exception | None = None
        pin = device.type == "cuda"
        for _ in range(max(1, inflight)):
            self.free.put(torch.empty(n_params, dtype=torch.float32, pin_memory=pin))
        self.thread = threading.Thread(target=self._run, name="snapshot-writer", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while True:
            item = self.work.get()
            if item is None:
                return
            row, buf, event = item
            try:
                if event is not None:
                    event.synchronize()
                self.mm[row] = buf.numpy()
            except Exception as exc:  # noqa: BLE001 - re-raised on the next submit/close
                self.error = exc
            finally:
                self.free.put(buf)

    def submit(self, row: int, flat: Tensor) -> None:
        if self.error is not None:
            raise RuntimeError("snapshot writer failed") from self.error
        buf = self.free.get()  # blocks once `inflight` writes are outstanding
        buf.copy_(flat, non_blocking=flat.is_cuda)
        event = None
        if flat.is_cuda:
            event = torch.cuda.Event()
            event.record()
        self.work.put((row, buf, event))

    def close(self) -> None:
        self.work.put(None)
        self.thread.join()
        self.mm.flush()
        if self.error is not None:
            raise RuntimeError("snapshot writer failed") from self.error


class Recorder:
    def __init__(
        self,
        cfg: LBConfig,
        model: torch.nn.Module,
        run_dir: Path,
        device: torch.device,
        resume: bool = False,
    ):
        self.cfg = cfg
        self.device = device
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "accum").mkdir(exist_ok=True)

        self.params = [p for _, p in model.named_parameters()]
        self.table, self.n_params = build_param_table(model, cfg.num_layers)
        self.n_tensors = len(self.table)
        self.slices = [slice(t["offset"], t["offset"] + t["numel"]) for t in self.table]
        self.snap_steps = cfg.snapshot_steps()
        self.snap_row = {s: i for i, s in enumerate(self.snap_steps)}

        flat_idx, sample_meta = sample_indices(self.table, cfg.sample_per_tensor, cfg.sample_seed)
        self.n_sample = len(flat_idx)
        self.sample_idx = torch.from_numpy(flat_idx).to(device)

        self.projection = project_storage(cfg, self.n_params, self.n_tensors, self.n_sample)

        def zeros() -> Tensor:
            return torch.zeros(self.n_params, dtype=torch.float32, device=device)

        self._prev = zeros()  # theta before the step
        self._delta = zeros()  # dtheta
        self._u = zeros()
        self._g = zeros()
        self._prev_delta = zeros()
        self._ema = zeros()  # EMA of dtheta^2
        self._stage = zeros()  # snapshot staging buffer
        self.acc_abs_d = zeros()
        self.acc_abs_g = zeros()
        self.acc_spark = zeros()
        self.acc_d2 = zeros()
        self.acc_g2 = zeros()
        self._ema_count = 0

        self._g_norm = torch.zeros(self.n_tensors, device=device)
        self._sample_g = torch.zeros(self.n_sample, device=device)
        self._numel_t = torch.tensor([t["numel"] for t in self.table], dtype=torch.float32, device=device)
        self._hyper: list[tuple[float, float, float]] | None = None  # (beta1, beta2, eps) per tensor

        self.writer = SnapshotWriter(
            self.run_dir / "snapshots.f32",
            len(self.snap_steps),
            self.n_params,
            device,
            cfg.snapshot_inflight,
            resume,
        )
        self.tensor_stats = open_memmap(
            self.run_dir / "tensor_stats.f32", (cfg.max_steps, self.n_tensors, N_TENSOR_COLS), resume
        )
        self.step_stats = open_memmap(self.run_dir / "step_stats.f32", (cfg.max_steps, N_STEP_COLS), resume)
        self.sample_arr = open_memmap(self.run_dir / "sample.f32", (cfg.max_steps, 4, self.n_sample), resume)

        if not resume:
            self._write_indices(sample_meta)

    # ------------------------------------------------------------------ indices

    def _write_indices(self, sample_meta: list[dict]) -> None:
        conv = conventions(self.cfg)
        (self.run_dir / "snapshots_index.json").write_text(
            json.dumps(
                {
                    "conventions": conv,
                    "steps": self.snap_steps,
                    "schedule": self.cfg.snapshot_schedule,
                    "n_params": self.n_params,
                    "dtype": "float32",
                    "order": "model.named_parameters()",
                    "tensors": self.table,
                },
                indent=2,
            )
        )
        (self.run_dir / "stats_index.json").write_text(
            json.dumps(
                {
                    "conventions": conv,
                    "row_for_step_t": "t - 1",
                    "tensor_names": [t["name"] for t in self.table],
                    "tensor_columns": TENSOR_COLUMNS,
                    "step_columns": STEP_COLUMNS,
                    "sample_rows": SAMPLE_ROWS,
                    "spark": {
                        "sigma": self.cfg.spark_sigma,
                        "ema_beta": self.cfg.spark_ema_beta,
                        "warmup_steps": self.cfg.spark_warmup,
                    },
                },
                indent=2,
            )
        )
        (self.run_dir / "sample_index.json").write_text(
            json.dumps(
                {
                    "conventions": conv,
                    "seed": self.cfg.sample_seed,
                    "per_tensor": self.cfg.sample_per_tensor,
                    "n_sample": self.n_sample,
                    "flat_indices": self.sample_idx.cpu().tolist(),
                    "tensors": sample_meta,
                },
                indent=2,
            )
        )
        (self.run_dir / "storage_projection.json").write_text(json.dumps(self.projection, indent=2))

    # ------------------------------------------------------------------ helpers

    def _gather_flat(self, out: Tensor) -> None:
        for p, sl in zip(self.params, self.slices):
            out[sl].copy_(p.detach().reshape(-1))

    def _per_tensor(self, flat: Tensor) -> Tensor:
        return torch.stack([flat[sl].sum() for sl in self.slices])

    # ------------------------------------------------------------------ hooks

    @torch.no_grad()
    def snapshot(self, step: int) -> None:
        if step not in self.snap_row:
            return
        self._gather_flat(self._stage)
        self.writer.submit(self.snap_row[step], self._stage)

    @torch.no_grad()
    def begin_step(self) -> None:
        self._gather_flat(self._prev)

    @torch.no_grad()
    def observe_grads(self) -> None:
        """Called after `backward()` and BEFORE gradient clipping."""
        for p, sl in zip(self.params, self.slices):
            if p.grad is None:
                self._g[sl].zero_()
            else:
                self._g[sl].copy_(p.grad.detach().reshape(-1))
        g2 = self._g * self._g
        self._g_norm = self._per_tensor(g2).sqrt()
        self.acc_abs_g.add_(self._g.abs())
        self.acc_g2.add_(g2)
        self._sample_g = self._g[self.sample_idx].clone()

    @torch.no_grad()
    def observe_step(
        self,
        step: int,
        optimizer: torch.optim.Optimizer,
        loss: float,
        lr: float,
        grad_norm: float,
        clip_factor: float,
    ) -> None:
        """Called after `optimizer.step()`. `step` is 1-based."""
        cfg = self.cfg
        if self._hyper is None:
            self._hyper = _hyper_per_param(optimizer, self.params)
        self._gather_flat(self._delta)
        self._delta.sub_(self._prev)  # dtheta

        # Adam's normalised step, recomputed from the optimiser state after the update
        for p, sl, (beta1, beta2, eps) in zip(self.params, self.slices, self._hyper):
            state = optimizer.state[p]
            if not state:
                self._u[sl].zero_()
                continue
            t = state["t"]
            lr_factor = (1 - beta2**t) ** 0.5 / (1 - beta1**t)
            denom = state["v"].sqrt().add(eps)
            self._u[sl].copy_((state["m"] / denom).reshape(-1) * lr_factor)

        abs_d = self._delta.abs()
        d2 = self._delta * self._delta

        theta_norm = self._per_tensor(self._prev * self._prev).sqrt()
        d_norm = self._per_tensor(d2).sqrt()
        u_norm = self._per_tensor(self._u * self._u).sqrt()
        dot = self._per_tensor(self._delta * self._prev_delta)
        prev_norm = self._per_tensor(self._prev_delta * self._prev_delta).sqrt()
        cos = dot / (d_norm * prev_norm)
        if self._ema_count == 0:
            cos = torch.full_like(cos, float("nan"))

        # running RMS of dtheta and the provisional spark fraction
        beta = cfg.spark_ema_beta
        self._ema.mul_(beta).add_(d2, alpha=1 - beta)
        self._ema_count += 1
        if self._ema_count > cfg.spark_warmup:
            rms = (self._ema / (1 - beta**self._ema_count)).sqrt()
            spark = (abs_d > cfg.spark_sigma * rms).float()
            self.acc_spark.add_(spark)
            spark_frac = self._per_tensor(spark) / self._numel_t
        else:
            spark_frac = torch.full((self.n_tensors,), float("nan"), device=self.device)

        self.acc_abs_d.add_(abs_d)
        self.acc_d2.add_(d2)

        stats = torch.stack([theta_norm, self._g_norm, u_norm, d_norm, cos, spark_frac], dim=1)
        sample = torch.stack(
            [
                self._prev[self.sample_idx],
                self._sample_g,
                self._u[self.sample_idx],
                self._delta[self.sample_idx],
            ]
        )

        row = step - 1
        self.tensor_stats[row] = stats.detach().to("cpu", torch.float32).numpy()
        self.sample_arr[row] = sample.detach().to("cpu", torch.float32).numpy()
        self.step_stats[row] = np.asarray([loss, lr, grad_norm, clip_factor], dtype=np.float32)

        self._prev_delta.copy_(self._delta)

    @torch.no_grad()
    def dump_accumulators(self, step: int, final: bool = False) -> None:
        arr = torch.stack([self.acc_abs_d, self.acc_abs_g, self.acc_spark]).cpu().numpy()
        path = self.run_dir / "accum" / f"accum_step{step:06d}.f32"
        arr.astype(np.float32).tofile(path)
        if final:
            arr2 = torch.stack([self.acc_d2, self.acc_g2]).cpu().numpy()
            arr2.astype(np.float32).tofile(self.run_dir / "accum" / "accum_final.f32")

    # ------------------------------------------------------------------ state

    def state_dict(self) -> dict:
        return {
            "acc_abs_d": self.acc_abs_d.cpu(),
            "acc_abs_g": self.acc_abs_g.cpu(),
            "acc_spark": self.acc_spark.cpu(),
            "acc_d2": self.acc_d2.cpu(),
            "acc_g2": self.acc_g2.cpu(),
            "ema": self._ema.cpu(),
            "prev_delta": self._prev_delta.cpu(),
            "ema_count": self._ema_count,
        }

    def load_state_dict(self, state: dict) -> None:
        self.acc_abs_d.copy_(state["acc_abs_d"])
        self.acc_abs_g.copy_(state["acc_abs_g"])
        self.acc_spark.copy_(state["acc_spark"])
        self.acc_d2.copy_(state["acc_d2"])
        self.acc_g2.copy_(state["acc_g2"])
        self._ema.copy_(state["ema"])
        self._prev_delta.copy_(state["prev_delta"])
        self._ema_count = state["ema_count"]

    def flush(self) -> None:
        self.tensor_stats.flush()
        self.step_stats.flush()
        self.sample_arr.flush()

    def close(self) -> None:
        self.flush()
        self.writer.close()


def _hyper_per_param(optimizer: torch.optim.Optimizer, params: list[Tensor]) -> list[tuple[float, float, float]]:
    """(beta1, beta2, eps) for each parameter, looked up once."""
    lookup: dict[int, tuple[float, float, float]] = {}
    for group in optimizer.param_groups:
        beta1, beta2 = group["betas"]
        for q in group["params"]:
            lookup[id(q)] = (beta1, beta2, group["eps"])
    missing = [i for i, p in enumerate(params) if id(p) not in lookup]
    if missing:
        raise KeyError(f"parameters {missing} are not in any optimiser group")
    return [lookup[id(p)] for p in params]
