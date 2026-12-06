from __future__ import annotations

import heapq
import itertools
import json
import os
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from multiprocessing import Pool

import regex

PRETOKEN_PATTERN = regex.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
SAFE_CUT = regex.compile(r"\n(?=\S)")


def _special_splitter(special_tokens: Iterable[str]) -> regex.Pattern | None:
    tokens = sorted(set(special_tokens), key=len, reverse=True)
    if not tokens:
        return None
    return regex.compile("(" + "|".join(regex.escape(t) for t in tokens) + ")")


def _count_pretokens(text: str, special_tokens: list[str]) -> Counter[str]:
    splitter = _special_splitter(special_tokens)
    pieces = splitter.split(text)[::2] if splitter else [text]
    counts: Counter[str] = Counter()
    for piece in pieces:
        counts.update(m.group() for m in PRETOKEN_PATTERN.finditer(piece))
    return counts


def _chunk_boundaries(path: str | os.PathLike, num_chunks: int, delimiter: bytes) -> list[int]:
    size = os.path.getsize(path)
    step = max(size // num_chunks, 1)
    boundaries = [i * step for i in range(num_chunks)] + [size]
    with open(path, "rb") as f:
        for i in range(1, len(boundaries) - 1):
            pos = boundaries[i]
            f.seek(pos)
            while True:
                block = f.read(1 << 16)
                if not block:
                    boundaries[i] = size
                    break
                found = block.find(delimiter)
                if found != -1:
                    boundaries[i] = pos + found
                    break
                pos += len(block)
    return sorted(set(boundaries))


def _count_chunk(args: tuple[str, int, int, list[str]]) -> Counter[str]:
    path, start, end, special_tokens = args
    with open(path, "rb") as f:
        f.seek(start)
        text = f.read(end - start).decode("utf-8", errors="ignore")
    return _count_pretokens(text, special_tokens)


def count_pretokens(path: str | os.PathLike, special_tokens: list[str], num_workers: int | None = None) -> Counter[str]:
    size = os.path.getsize(path)
    if num_workers is None:
        num_workers = 1 if size < (32 << 20) else (os.cpu_count() or 1)
    if num_workers <= 1 or not special_tokens:
        with open(path, encoding="utf-8") as f:
            return _count_pretokens(f.read(), special_tokens)
    delimiter = special_tokens[0].encode("utf-8")
    bounds = _chunk_boundaries(path, num_workers * 8, delimiter)
    jobs = [(str(path), s, e, special_tokens) for s, e in itertools.pairwise(bounds)]
    total: Counter[str] = Counter()
    with Pool(num_workers) as pool:
        for counts in pool.imap_unordered(_count_chunk, jobs):
            total.update(counts)
    return total


class _Desc:
    __slots__ = ("value",)

    def __init__(self, value: tuple[bytes, bytes]):
        self.value = value

    def __lt__(self, other: _Desc) -> bool:
        return self.value > other.value

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Desc) and self.value == other.value


def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    num_workers: int | None = None,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    vocab: dict[int, bytes] = {}
    for token in special_tokens:
        vocab[len(vocab)] = token.encode("utf-8")
    byte_offset = len(vocab)
    for b in range(256):
        vocab[byte_offset + b] = bytes([b])

    pretoken_counts = count_pretokens(input_path, special_tokens, num_workers)
    words: list[list[int]] = []
    freqs: list[int] = []
    for pretoken, count in pretoken_counts.items():
        words.append([byte_offset + b for b in pretoken.encode("utf-8")])
        freqs.append(count)

    pair_counts: defaultdict[tuple[int, int], int] = defaultdict(int)
    pair_words: defaultdict[tuple[int, int], set[int]] = defaultdict(set)
    for idx, word in enumerate(words):
        for pair in itertools.pairwise(word):
            pair_counts[pair] += freqs[idx]
            pair_words[pair].add(idx)

    heap = [(-c, _Desc((vocab[p[0]], vocab[p[1]])), p) for p, c in pair_counts.items()]
    heapq.heapify(heap)

    merges: list[tuple[bytes, bytes]] = []
    while len(vocab) < vocab_size and heap:
        neg_count, _, pair = heapq.heappop(heap)
        if pair_counts.get(pair, 0) != -neg_count or neg_count == 0:
            continue
        new_id = len(vocab)
        a, b = pair
        vocab[new_id] = vocab[a] + vocab[b]
        merges.append((vocab[a], vocab[b]))

        touched: set[tuple[int, int]] = set()
        for idx in pair_words.pop(pair):
            word = words[idx]
            freq = freqs[idx]
            merged: list[int] = []
            i = 0
            changed = False
            while i < len(word):
                if i + 1 < len(word) and word[i] == a and word[i + 1] == b:
                    merged.append(new_id)
                    i += 2
                    changed = True
                else:
                    merged.append(word[i])
                    i += 1
            if not changed:
                continue
            for p in itertools.pairwise(word):
                pair_counts[p] -= freq
                touched.add(p)
            for p in itertools.pairwise(merged):
                pair_counts[p] += freq
                pair_words[p].add(idx)
                touched.add(p)
            words[idx] = merged

        pair_counts.pop(pair, None)
        for p in touched:
            if p == pair:
                continue
            count = pair_counts.get(p, 0)
            if count > 0:
                heapq.heappush(heap, (-count, _Desc((vocab[p[0]], vocab[p[1]])), p))
            else:
                pair_counts.pop(p, None)

    return vocab, merges


class Tokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ):
        self.vocab = dict(vocab)
        self.special_tokens = list(special_tokens or [])
        self.token_to_id = {v: k for k, v in self.vocab.items()}
        for token in self.special_tokens:
            encoded = token.encode("utf-8")
            if encoded not in self.token_to_id:
                new_id = len(self.vocab)
                self.vocab[new_id] = encoded
                self.token_to_id[encoded] = new_id
        self.merge_ranks = {(self.token_to_id[a], self.token_to_id[b]): rank for rank, (a, b) in enumerate(merges)}
        self.merge_result = {(self.token_to_id[a], self.token_to_id[b]): self.token_to_id[a + b] for a, b in merges}
        self.splitter = _special_splitter(self.special_tokens)
        self.special_ids = {t: self.token_to_id[t.encode("utf-8")] for t in self.special_tokens}
        self.cache: dict[str, list[int]] = {}

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str | os.PathLike,
        merges_filepath: str | os.PathLike,
        special_tokens: list[str] | None = None,
    ) -> Tokenizer:
        with open(vocab_filepath, encoding="utf-8") as f:
            vocab = {int(k): bytes.fromhex(v) for k, v in json.load(f).items()}
        with open(merges_filepath, encoding="utf-8") as f:
            merges = [tuple(bytes.fromhex(part) for part in line.split()) for line in f if line.strip()]
        return cls(vocab, merges, special_tokens)

    def save(self, vocab_filepath: str | os.PathLike, merges_filepath: str | os.PathLike) -> None:
        save_tokenizer(self.vocab, self._merges(), vocab_filepath, merges_filepath)

    def _merges(self) -> list[tuple[bytes, bytes]]:
        ordered = sorted(self.merge_ranks.items(), key=lambda kv: kv[1])
        return [(self.vocab[a], self.vocab[b]) for (a, b), _ in ordered]

    def _encode_pretoken(self, pretoken: str) -> list[int]:
        cached = self.cache.get(pretoken)
        if cached is not None:
            return cached
        ids = [self.token_to_id[bytes([b])] for b in pretoken.encode("utf-8")]
        while len(ids) > 1:
            best_rank = None
            best_pos = -1
            for i in range(len(ids) - 1):
                rank = self.merge_ranks.get((ids[i], ids[i + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pos = i
            if best_rank is None:
                break
            pair = (ids[best_pos], ids[best_pos + 1])
            new_id = self.merge_result[pair]
            merged: list[int] = []
            i = 0
            while i < len(ids):
                if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged
        if len(self.cache) < 1_000_000:
            self.cache[pretoken] = ids
        return ids

    def _encode_plain(self, text: str, out: list[int]) -> None:
        for match in PRETOKEN_PATTERN.finditer(text):
            out.extend(self._encode_pretoken(match.group()))

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        if self.splitter is None:
            self._encode_plain(text, out)
            return out
        for i, piece in enumerate(self.splitter.split(text)):
            if i % 2:
                out.append(self.special_ids[piece])
            elif piece:
                self._encode_plain(piece, out)
        return out

    def encode_iterable(self, iterable: Iterable[str], buffer_chars: int = 1 << 16) -> Iterator[int]:
        buffer = ""
        for chunk in iterable:
            buffer += chunk
            if len(buffer) < buffer_chars:
                continue
            cut = None
            for match in SAFE_CUT.finditer(buffer, max(0, len(buffer) - buffer_chars)):
                cut = match.start()
            if cut:
                yield from self.encode(buffer[:cut])
                buffer = buffer[cut:]
        if buffer:
            yield from self.encode(buffer)

    def decode(self, ids: Iterable[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")


def save_tokenizer(
    vocab: dict[int, bytes],
    merges: list[tuple[bytes, bytes]],
    vocab_filepath: str | os.PathLike,
    merges_filepath: str | os.PathLike,
) -> None:
    with open(vocab_filepath, "w", encoding="utf-8") as f:
        json.dump({str(k): v.hex() for k, v in sorted(vocab.items())}, f, indent=0)
    with open(merges_filepath, "w", encoding="utf-8") as f:
        f.writelines(f"{a.hex()} {b.hex()}\n" for a, b in merges)
