"""Correctness of the instrumentation (CPU)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import load_f32, read_index, tiny_config

from lb.storage import N_STEP_COLS, N_TENSOR_COLS
from lb.train import build_model, train

# ---------------------------------------------------------------- helpers


def flat_from_state_dict(sd: dict, names: list[str]) -> np.ndarray:
    return np.concatenate([sd[n].detach().cpu().numpy().reshape(-1) for n in names])


def artefacts(cfg, run_dir: Path) -> dict:
    idx = read_index(run_dir, "snapshots_index.json")
    names = [t["name"] for t in idx["tensors"]]
    n_params = idx["n_params"]
    n_tensors = len(names)
    sidx = read_index(run_dir, "sample_index.json")
    n_sample = sidx["n_sample"]
    return {
        "index": idx,
        "names": names,
        "n_params": n_params,
        "sample_flat": np.asarray(sidx["flat_indices"], dtype=np.int64),
        "snapshots": load_f32(run_dir / "snapshots.f32", (len(idx["steps"]), n_params)),
        "snap_steps": idx["steps"],
        "tensor_stats": load_f32(run_dir / "tensor_stats.f32", (cfg.max_steps, n_tensors, N_TENSOR_COLS)),
        "step_stats": load_f32(run_dir / "step_stats.f32", (cfg.max_steps, N_STEP_COLS)),
        "sample": load_f32(run_dir / "sample.f32", (cfg.max_steps, 4, n_sample)),
    }


def do_run(token_file: str, root: Path, name: str, **overrides):
    run_dir = root / name
    cfg = tiny_config(token_file, run_dir, **overrides)
    train(cfg, run_dir)
    return cfg, run_dir


@pytest.fixture(scope="module")
def ref(token_file, tmp_path_factory):
    root = tmp_path_factory.mktemp("runs")
    cfg, run_dir = do_run(token_file, root, "ref")
    return cfg, run_dir, artefacts(cfg, run_dir), root


# ---------------------------------------------------------------- test 1


def test_snapshot_row_equals_live_weights(ref, token_file, tmp_path_factory):
    cfg, run_dir, art, _ = ref
    root = tmp_path_factory.mktemp("snapcheck")
    # an independent run truncated at step 20 reproduces the trajectory exactly
    # (the LR schedule depends on cosine_cycle_steps, not on max_steps)
    _short_cfg, short_dir = do_run(token_file, root, "short", max_steps=20, checkpoint_interval=20)
    sd = torch.load(short_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
    live = flat_from_state_dict(sd["model"], art["names"])
    row = art["snap_steps"].index(20)
    assert np.array_equal(art["snapshots"][row], live)

    final = torch.load(run_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
    live_final = flat_from_state_dict(final["model"], art["names"])
    assert np.array_equal(art["snapshots"][art["snap_steps"].index(40)], live_final)

    # step 0 is the initialisation
    model = build_model(cfg, torch.device("cpu"))
    init = flat_from_state_dict(dict(model.named_parameters()), art["names"])
    assert np.array_equal(art["snapshots"][art["snap_steps"].index(0)], init)


# ---------------------------------------------------------------- test 2


def test_sum_of_dtheta_equals_snapshot_difference(ref):
    _, _, art, _ = ref
    a, b = 10, 20
    ra, rb = art["snap_steps"].index(a), art["snap_steps"].index(b)
    idx = art["sample_flat"]
    snap_delta = art["snapshots"][rb][idx] - art["snapshots"][ra][idx]
    # rows a..b-1 hold steps a+1..b
    summed = art["sample"][a:b, 3, :].astype(np.float64).sum(axis=0)
    scale = max(np.abs(snap_delta).max(), 1e-12)
    assert np.allclose(summed, snap_delta, rtol=1e-4, atol=1e-6 * scale)


# ---------------------------------------------------------------- test 3


def test_u_and_dtheta_match_hand_recomputed_adamw(ref):
    cfg, _run_dir, art, _ = ref
    idx = art["sample_flat"]
    sample = art["sample"].astype(np.float64)
    step_stats = art["step_stats"].astype(np.float64)

    # which sampled weights are decayed (dim >= 2) and which are not
    tensors = art["index"]["tensors"]
    decayed = np.zeros(art["n_params"], dtype=bool)
    for t in tensors:
        if len(t["shape"]) >= 2:
            decayed[t["offset"] : t["offset"] + t["numel"]] = True
    wd = np.where(decayed[idx], cfg.weight_decay, 0.0)

    b1, b2, eps = cfg.beta1, cfg.beta2, cfg.eps
    m = np.zeros(len(idx))
    v = np.zeros(len(idx))
    for t in range(1, cfg.max_steps + 1):
        theta, g, u_rec, d_rec = sample[t - 1]
        _, lr, _, clip_factor = step_stats[t - 1]
        g_eff = g * clip_factor  # the optimiser sees the clipped gradient
        m = b1 * m + (1 - b1) * g_eff
        v = b2 * v + (1 - b2) * g_eff * g_eff
        lr_factor = np.sqrt(1 - b2**t) / (1 - b1**t)
        u = lr_factor * m / (np.sqrt(v) + eps)
        theta_after = theta * (1 - lr * wd) - lr * u
        d = theta_after - theta
        assert np.allclose(u, u_rec, rtol=2e-3, atol=1e-5), f"u mismatch at step {t}"
        # dtheta is a difference of nearly equal fp32 numbers, so it is only pinned down
        # to within a few fp32 ulps of theta
        ulp = np.spacing(np.abs(theta).astype(np.float32)).astype(np.float64)
        assert np.all(np.abs(d - d_rec) <= 2e-3 * np.abs(d_rec) + 8 * ulp), f"dtheta mismatch at step {t}"


# ---------------------------------------------------------------- test 4


def test_accumulators_match_sample(ref):
    cfg, run_dir, art, _ = ref
    idx = art["sample_flat"]
    step = cfg.max_steps
    acc = load_f32(run_dir / "accum" / f"accum_step{step:06d}.f32", (3, art["n_params"]))
    final = load_f32(run_dir / "accum" / "accum_final.f32", (2, art["n_params"]))
    sample = art["sample"][:step].astype(np.float64)

    sum_abs_d = np.abs(sample[:, 3, :]).sum(axis=0)
    sum_abs_g = np.abs(sample[:, 1, :]).sum(axis=0)
    assert np.allclose(acc[0][idx], sum_abs_d, rtol=1e-4, atol=1e-9)
    assert np.allclose(acc[1][idx], sum_abs_g, rtol=1e-4, atol=1e-9)
    assert np.allclose(final[0][idx], (sample[:, 3, :] ** 2).sum(axis=0), rtol=1e-3, atol=1e-16)
    assert np.allclose(final[1][idx], (sample[:, 1, :] ** 2).sum(axis=0), rtol=1e-3, atol=1e-16)

    # spark counts, recomputed in fp32 to mirror the recorder's arithmetic
    beta = np.float32(cfg.spark_ema_beta)
    ema = np.zeros(len(idx), dtype=np.float32)
    count = np.zeros(len(idx), dtype=np.float32)
    d_all = art["sample"][:step, 3, :]
    for t in range(1, step + 1):
        d = d_all[t - 1]
        ema = ema * beta + (np.float32(1) - beta) * (d * d)
        if t > cfg.spark_warmup:
            rms = np.sqrt(ema / (1 - float(beta) ** t)).astype(np.float32)
            count += (np.abs(d) > np.float32(cfg.spark_sigma) * rms).astype(np.float32)
    assert np.array_equal(acc[2][idx], count)


# ---------------------------------------------------------------- test 5


def test_resume_is_bit_exact(ref, token_file, tmp_path_factory):
    cfg, ref_dir, _art, _ = ref
    root = tmp_path_factory.mktemp("resume")
    # phase 1: identical config, stopped after 20 of 40 steps
    part_dir = root / "part"
    part_cfg = tiny_config(token_file, part_dir, stop_after_steps=20)
    train(part_cfg, part_dir)
    # phase 2: resume into the same directory
    cont_cfg = tiny_config(token_file, part_dir, resume=str(part_dir / "checkpoint.pt"))
    train(cont_cfg, part_dir)

    a = artefacts(cfg, ref_dir)
    b = artefacts(cont_cfg, part_dir)
    for key in ("snapshots", "tensor_stats", "step_stats", "sample"):
        x, y = a[key], b[key]
        assert np.array_equal(np.nan_to_num(x, nan=-7.0), np.nan_to_num(y, nan=-7.0)), key

    sa = torch.load(ref_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
    sb = torch.load(part_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
    for name in a["names"]:
        assert torch.equal(sa["model"][name], sb["model"][name]), name
    assert sa["data_rng"] == sb["data_rng"]

    acc_a = load_f32(ref_dir / "accum" / "accum_step000040.f32", (3, a["n_params"]))
    acc_b = load_f32(part_dir / "accum" / "accum_step000040.f32", (3, a["n_params"]))
    assert np.array_equal(acc_a, acc_b)


# ---------------------------------------------------------------- test 6


def test_two_identical_runs_are_bitwise_identical(ref, token_file, tmp_path_factory):
    _cfg, _ref_dir, a, _ = ref
    root = tmp_path_factory.mktemp("repeat")
    cfg2, dir2 = do_run(token_file, root, "again")
    b = artefacts(cfg2, dir2)
    for key in ("snapshots", "tensor_stats", "step_stats", "sample"):
        assert np.array_equal(np.nan_to_num(a[key], nan=-7.0), np.nan_to_num(b[key], nan=-7.0)), key


def test_data_seed_does_not_change_initial_weights(ref, token_file, tmp_path_factory):
    _cfg, _ref_dir, a, _ = ref
    root = tmp_path_factory.mktemp("dataseed")
    cfg2, dir2 = do_run(token_file, root, "other_data_seed", data_seed=12345)
    b = artefacts(cfg2, dir2)
    r0a, r0b = a["snap_steps"].index(0), b["snap_steps"].index(0)
    assert np.array_equal(a["snapshots"][r0a], b["snapshots"][r0b])
    # and the trajectory does differ, so the test is not vacuous
    assert not np.array_equal(a["snapshots"][-1], b["snapshots"][-1])


def test_init_seed_does_not_change_batch_tokens(token_file, tmp_path_factory):
    from lb.data import get_batch

    root = tmp_path_factory.mktemp("initseed")
    data = np.memmap(token_file, dtype=np.uint16, mode="r")
    batches = []
    for init_seed in (0, 7):
        cfg = tiny_config(token_file, root / f"i{init_seed}", init_seed=init_seed)
        model = build_model(cfg, torch.device("cpu"))  # consumes the torch RNG
        rng = np.random.default_rng(cfg.data_seed)
        xs = [get_batch(data, cfg.batch_size, cfg.context_length, torch.device("cpu"), rng)[0] for _ in range(5)]
        batches.append((xs, model))
    for x0, x1 in zip(batches[0][0], batches[1][0]):
        assert torch.equal(x0, x1)
    # the models really do differ
    p0 = batches[0][1].token_embeddings.weight
    p1 = batches[1][1].token_embeddings.weight
    assert not torch.equal(p0, p1)


# ---------------------------------------------------------------- success criterion


def test_recording_does_not_change_the_trained_weights(ref, token_file, tmp_path_factory):
    _cfg, ref_dir, art, _ = ref
    root = tmp_path_factory.mktemp("norecord")
    _cfg_off, dir_off = do_run(token_file, root, "off", record=False)
    on = torch.load(ref_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
    off = torch.load(dir_off / "checkpoint.pt", map_location="cpu", weights_only=False)
    for name in art["names"]:
        assert torch.equal(on["model"][name], off["model"][name]), name


# ---------------------------------------------------------------- metadata


def test_role_tags_and_index(ref):
    _, run_dir, art, _ = ref
    roles = {t["name"]: t["role"] for t in art["index"]["tensors"]}
    assert roles["token_embeddings.weight"] == "write"
    assert roles["lm_head.weight"] == "read"
    assert roles["layers.0.attn.output_proj.weight"] == "write"
    for leaf in ("q_proj", "k_proj", "v_proj"):
        assert roles[f"layers.0.attn.{leaf}.weight"] == "read"
    assert roles["layers.0.ffn.w1.weight"] == "read"
    assert roles["layers.0.ffn.w2.weight"] == "write"
    assert roles["layers.0.ffn.w3.weight"] == "read"
    assert roles["layers.0.ln1.weight"] == "norm"
    assert roles["ln_final.weight"] == "norm"

    evals = [json.loads(ln) for ln in (run_dir / "evals.jsonl").read_text().splitlines()]
    assert evals and {"step", "val_loss_fixed", "induction_score"} <= set(evals[0])
    assert len(evals[0]["induction_attention"]) == 2  # one list per layer
    assert len(evals[0]["induction_attention"][0]) == 4  # one score per head
