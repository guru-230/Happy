"""
GenesisAI Studio v2.0 Pro — Byte-Pair Encoding (BPE) Subword Tokenizer
Supports special control tokens for Single-Task, Multi-Task, and Autonomous Agentic AI,
fast encode caching, and full JSON save/load.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

SPECIAL_TOKENS = [
    "<PAD>",
    "<UNK>",
    "<BOS>",
    "<EOS>",
    "<USER>",
    "<AI>",
    "<SYSTEM>",
    "<THOUGHT>",
    "<ACTION>",
    "<OBSERVATION>",
]


class BPETokenizer:
    def __init__(self) -> None:
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}
        self.merges: List[Tuple[str, str]] = []
        self.merge_ranks: Dict[Tuple[str, str], int] = {}
        self._special_set = set(SPECIAL_TOKENS)
        self._bpe_cache: Dict[str, List[str]] = {}
        self._init_specials()

    def _init_specials(self) -> None:
        self.token_to_id = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
        self.id_to_token = {i: tok for i, tok in enumerate(SPECIAL_TOKENS)}

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    @property
    def pad_id(self) -> int:
        return self.token_to_id["<PAD>"]

    @property
    def unk_id(self) -> int:
        return self.token_to_id["<UNK>"]

    @property
    def bos_id(self) -> int:
        return self.token_to_id["<BOS>"]

    @property
    def eos_id(self) -> int:
        return self.token_to_id["<EOS>"]

    def _split_keeping_specials(self, text: str) -> List[str]:
        pattern = "(" + "|".join(re.escape(t) for t in SPECIAL_TOKENS) + ")"
        return [p for p in re.split(pattern, text) if p]

    def _pre_tokenize(self, text: str) -> List[str]:
        chunks = re.findall(r"\s?\w+|[^\s\w]+|\s+", text, flags=re.UNICODE)
        return [c.replace(" ", "Ġ").replace("\n", "Ċ") for c in chunks if c]

    def train(self, texts: List[str], target_vocab_size: int = 512, min_freq: int = 2) -> Dict[str, float]:
        self._init_specials()
        self.merges = []
        self.merge_ranks = {}
        self._bpe_cache = {}

        word_freqs: Counter[Tuple[str, ...]] = Counter()
        char_set = set()

        for text in texts:
            for seg in self._split_keeping_specials(text):
                if seg in self._special_set:
                    continue
                for chunk in self._pre_tokenize(seg):
                    chars = tuple(chunk)
                    if chars:
                        word_freqs[chars] += 1
                        char_set.update(chars)

        for ch in sorted(char_set):
            if ch not in self.token_to_id:
                idx = len(self.token_to_id)
                self.token_to_id[ch] = idx
                self.id_to_token[idx] = ch

        while len(self.token_to_id) < target_vocab_size:
            pair_freqs: Counter[Tuple[str, str]] = Counter()
            for symbols, freq in word_freqs.items():
                if len(symbols) < 2:
                    continue
                for i in range(len(symbols) - 1):
                    pair_freqs[(symbols[i], symbols[i + 1])] += freq
            if not pair_freqs:
                break
            best_pair, best_count = pair_freqs.most_common(1)[0]
            if best_count < min_freq:
                break

            merged = best_pair[0] + best_pair[1]
            self.merges.append(best_pair)
            self.merge_ranks[best_pair] = len(self.merges) - 1
            if merged not in self.token_to_id:
                idx = len(self.token_to_id)
                self.token_to_id[merged] = idx
                self.id_to_token[idx] = merged

            a, b = best_pair
            new_freqs: Counter[Tuple[str, ...]] = Counter()
            for symbols, freq in word_freqs.items():
                out: List[str] = []
                i, n = 0, len(symbols)
                while i < n:
                    if i < n - 1 and symbols[i] == a and symbols[i + 1] == b:
                        out.append(merged)
                        i += 2
                    else:
                        out.append(symbols[i])
                        i += 1
                new_freqs[tuple(out)] += freq
            word_freqs = new_freqs

        sample = "\n".join(texts[:25])[:6000]
        compression = round(max(len(sample), 1) / max(len(self.encode(sample)), 1), 2)
        return {
            "vocab_size": float(self.vocab_size),
            "num_merges": float(len(self.merges)),
            "compression_ratio": compression,
        }

    def _apply_bpe(self, chunk: str) -> List[str]:
        cached = self._bpe_cache.get(chunk)
        if cached is not None:
            return cached
        symbols = list(chunk)
        while len(symbols) > 1:
            best_rank = None
            best_idx = -1
            for i in range(len(symbols) - 1):
                rank = self.merge_ranks.get((symbols[i], symbols[i + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_idx = i
            if best_idx == -1:
                break
            merged = symbols[best_idx] + symbols[best_idx + 1]
            symbols = symbols[:best_idx] + [merged] + symbols[best_idx + 2 :]
        self._bpe_cache[chunk] = symbols
        return symbols

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        ids: List[int] = []
        if add_bos:
            ids.append(self.bos_id)
        for seg in self._split_keeping_specials(text):
            if seg in self._special_set:
                ids.append(self.token_to_id[seg])
                continue
            for chunk in self._pre_tokenize(seg):
                for sym in self._apply_bpe(chunk):
                    ids.append(self.token_to_id.get(sym, self.unk_id))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        out = []
        for idx in ids:
            tok = self.id_to_token.get(int(idx), "")
            if skip_special_tokens and tok in self._special_set:
                continue
            out.append(tok)
        return "".join(out).replace("Ġ", " ").replace("Ċ", "\n")

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "2.0",
            "special_tokens": SPECIAL_TOKENS,
            "token_to_id": self.token_to_id,
            "merges": [list(p) for p in self.merges],
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        tok = cls()
        tok.token_to_id = {k: int(v) for k, v in payload["token_to_id"].items()}
        tok.id_to_token = {int(v): k for k, v in tok.token_to_id.items()}
        tok.merges = [tuple(p) for p in payload["merges"]]
        tok.merge_ranks = {p: i for i, p in enumerate(tok.merges)}
        return tok
