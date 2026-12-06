from __future__ import annotations

import argparse

import torch

from tinylm.model import TransformerLM
from tinylm.tokenizer import Tokenizer
from tinylm.train import pick_device

EOS = "<|endoftext|>"


def load_model(checkpoint: str, device: torch.device) -> TransformerLM:
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = state["config"]
    model = TransformerLM(
        cfg["vocab_size"],
        cfg["context_length"],
        cfg["d_model"],
        cfg["num_layers"],
        cfg["num_heads"],
        cfg["d_ff"],
        cfg["rope_theta"],
        cfg.get("fused_attention", False),
    )
    model.load_state_dict(state["model"])
    return model.to(device).eval()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="runs/tinystories/checkpoint.pt")
    parser.add_argument("--tokenizer", default="tokenizer/tinystories-10k")
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = pick_device(args.device)
    tokenizer = Tokenizer.from_files(f"{args.tokenizer}-vocab.json", f"{args.tokenizer}-merges.txt", [EOS])
    model = load_model(args.checkpoint, device)
    eos_id = tokenizer.special_ids[EOS]
    generator = torch.Generator(device=device).manual_seed(args.seed)
    prompt = torch.tensor([tokenizer.encode(args.prompt)], device=device)
    for i in range(args.num_samples):
        ids = model.generate(prompt, args.max_new_tokens, args.temperature, args.top_p, eos_id, generator)[0].tolist()
        if eos_id in ids:
            ids = ids[: ids.index(eos_id)]
        print(f"--- sample {i + 1} ({len(ids) - prompt.shape[1]} new tokens) ---")
        print(tokenizer.decode(ids))
        print()


if __name__ == "__main__":
    main()
