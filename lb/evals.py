"""Evaluations run during instrumented training.

- fixed-batch validation loss (the same 40 batches at every eval)
- induction score: mean loss on the second half minus the first half of sequences made of
  `repeat_len` random tokens repeated twice. More negative = stronger in-context copying.
- optional per-head induction attention score, obtained with forward hooks on the q/k
  projections and RoPE re-applied outside the model, so no vendored file is touched.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from einops import rearrange
from torch import Tensor

from tinylm.model import cross_entropy, softmax


@torch.no_grad()
def fixed_batch_loss(model: torch.nn.Module, batches, device: torch.device) -> float:
    was_training = model.training
    model.eval()
    total, n = 0.0, 0
    for x, y in batches:
        loss = cross_entropy(model(x.to(device)), y.to(device))
        total += float(loss) * x.shape[0]
        n += x.shape[0]
    if was_training:
        model.train()
    return total / max(n, 1)


@torch.no_grad()
def streaming_loss(model: torch.nn.Module, batch_iter, device: torch.device) -> tuple[float, int]:
    """Token-weighted mean loss over an iterator of (x, y) CPU batches."""
    was_training = model.training
    model.eval()
    total, n_tok = 0.0, 0
    for x, y in batch_iter:
        tokens = y.numel()
        loss = cross_entropy(model(x.to(device)), y.to(device))
        total += float(loss) * tokens
        n_tok += tokens
    if was_training:
        model.train()
    return total / max(n_tok, 1), n_tok


def induction_sequences(n_seqs: int, repeat_len: int, vocab_size: int, seed: int) -> Tensor:
    """`n_seqs` sequences of `repeat_len` random tokens repeated twice (length 2*repeat_len)."""
    rng = np.random.default_rng(seed)
    half = rng.integers(0, vocab_size, size=(n_seqs, repeat_len))
    return torch.from_numpy(np.concatenate([half, half], axis=1).astype(np.int64))


@torch.no_grad()
def induction_score(model: torch.nn.Module, seqs: Tensor, device: torch.device) -> dict:
    """Mean per-token loss on the second copy minus the first copy."""
    was_training = model.training
    model.eval()
    seqs = seqs.to(device)
    repeat_len = seqs.shape[1] // 2
    x, y = seqs[:, :-1], seqs[:, 1:]
    logits = model(x).float()
    logp = logits - logits.logsumexp(dim=-1, keepdim=True)
    nll = -logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)  # [n, 2L-1]; column j predicts position j+1
    first = nll[:, : repeat_len - 1].mean()  # target positions 1 .. L-1
    second = nll[:, repeat_len - 1 :].mean()  # target positions L .. 2L-1
    if was_training:
        model.train()
    return {
        "induction_score": float(second - first),
        "induction_loss_first_half": float(first),
        "induction_loss_second_half": float(second),
    }


@torch.no_grad()
def per_head_induction_attention(model: torch.nn.Module, seqs: Tensor, device: torch.device) -> list[list[float]]:
    """Mean attention mass that each head puts on the induction offset.

    For a query at position i >= L (second copy), the token that followed the matching
    token in the first copy sits at position i - L + 1. The score is the mean attention
    weight there, over all second-copy queries and sequences.
    """
    was_training = model.training
    model.eval()
    seqs = seqs.to(device)
    repeat_len = seqs.shape[1] // 2
    x = seqs[:, :-1]
    seq_len = x.shape[1]

    captured: dict[tuple[int, str], Tensor] = {}
    handles = []
    for li, layer in enumerate(model.layers):
        for tag, mod in (("q", layer.attn.q_proj), ("k", layer.attn.k_proj)):

            def hook(_m, _inp, out, li=li, tag=tag):
                captured[(li, tag)] = out.detach()

            handles.append(mod.register_forward_hook(hook))
    try:
        model(x)
    finally:
        for h in handles:
            h.remove()

    positions = torch.arange(seq_len, device=device)
    causal = torch.ones(seq_len, seq_len, dtype=torch.bool, device=device).tril()
    query_pos = torch.arange(repeat_len, seq_len, device=device)
    key_pos = query_pos - repeat_len + 1

    scores_out: list[list[float]] = []
    for li, layer in enumerate(model.layers):
        attn = layer.attn
        h = attn.num_heads
        q = rearrange(captured[(li, "q")], "... s (h d) -> ... h s d", h=h)
        k = rearrange(captured[(li, "k")], "... s (h d) -> ... h s d", h=h)
        if attn.rope is not None:
            q = attn.rope(q, positions)
            k = attn.rope(k, positions)
        logits = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
        logits = logits.masked_fill(~causal, float("-inf"))
        probs = softmax(logits, dim=-1)  # [b, h, s, s]
        picked = probs[:, :, query_pos, key_pos]  # [b, h, n_query]
        scores_out.append(picked.mean(dim=(0, 2)).float().cpu().tolist())
        del logits, probs, q, k
    if was_training:
        model.train()
    return scores_out
