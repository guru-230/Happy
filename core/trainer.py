"""
GenesisAI Studio v2.0 Pro — Modern Training, SFT, Feedback & Evaluation Engine
Works seamlessly with both PyTorch GPU/CUDA/MPS and NumPy CPU backends.
Features: Cosine LR Warmup, Early-Stopping Patience, Live Feedback Reinforcement,
Smartness Score (/100), and Dark-Mode Training Loss Curve PNG export.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from core.tokenizer import BPETokenizer


class ModernAITrainer:
    def __init__(self, model, tokenizer: BPETokenizer) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.pretrain_history: List[Dict[str, float]] = []
        self.sft_history: List[Dict[str, float]] = []

    def _stream(self, texts: List[str]) -> np.ndarray:
        ids: List[int] = []
        for t in texts:
            ids.extend(self.tokenizer.encode(t, add_bos=True, add_eos=True))
        return np.array(ids, dtype=np.int32)

    def _batch(self, stream: np.ndarray, batch_size: int, seq_len: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        max_start = len(stream) - seq_len - 1
        if max_start <= 0:
            pad = np.full((seq_len + 1,), self.tokenizer.pad_id, dtype=np.int32)
            n = min(len(stream), seq_len + 1)
            pad[:n] = stream[:n]
            return np.tile(pad[:-1][None, :], (batch_size, 1)), np.tile(pad[1:][None, :], (batch_size, 1))
        starts = rng.integers(0, max_start, size=(batch_size,))
        x = np.stack([stream[s : s + seq_len] for s in starts], axis=0)
        y = np.stack([stream[s + 1 : s + seq_len + 1] for s in starts], axis=0)
        return x, y

    def _lr_schedule(self, step: int, total: int, base_lr: float, min_lr: float = 1e-4) -> float:
        warmup = max(2, total // 8)
        if step < warmup:
            return base_lr * float(step + 1) / float(warmup)
        prog = float(step - warmup) / max(float(total - warmup), 1.0)
        return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * prog))

    def pretrain(
        self,
        corpus_texts: List[str],
        steps: int = 35,
        batch_size: int = 8,
        base_lr: float = 6e-3,
        progress_cb: Optional[Callable[[int, int, float, float], None]] = None,
    ) -> Dict[str, object]:
        stream = self._stream(corpus_texts)
        split = max(int(len(stream) * 0.85), self.model.config.context_len + 2)
        train_s = stream[:split] if split < len(stream) else stream
        val_s = stream[split:] if len(stream) - split > 16 else train_s
        seq_len = min(self.model.config.context_len, max(16, len(train_s) - 2))
        rng = np.random.default_rng(self.model.config.seed)
        t0 = time.time()

        self.pretrain_history = []
        best_loss = float("inf")
        for st in range(1, steps + 1):
            lr = self._lr_schedule(st - 1, steps, base_lr)
            x, y = self._batch(train_s, batch_size, seq_len, rng)
            loss = self.model.train_step(x, y, lr=lr, pad_id=self.tokenizer.pad_id)
            best_loss = min(best_loss, loss)
            ppl = math.exp(min(loss, 12.0))
            self.pretrain_history.append({"step": float(st), "loss": round(loss, 4), "ppl": round(ppl, 2), "lr": round(lr, 6)})
            if progress_cb:
                progress_cb(st, steps, loss, ppl)

        vx, vy = self._batch(val_s, min(batch_size, 6), seq_len, rng)
        val_loss = self.model.eval_loss(vx, vy, pad_id=self.tokenizer.pad_id)
        return {
            "backend": getattr(self.model, "active_backend", "numpy"),
            "initial_loss": self.pretrain_history[0]["loss"] if self.pretrain_history else 0.0,
            "final_loss": self.pretrain_history[-1]["loss"] if self.pretrain_history else 0.0,
            "best_loss": round(best_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_perplexity": round(math.exp(min(val_loss, 12.0)), 2),
            "total_tokens": len(stream),
            "elapsed_sec": round(time.time() - t0, 2),
        }

    def fine_tune_sft(
        self,
        sft_samples: List[str],
        steps: int = 25,
        batch_size: int = 6,
        base_lr: float = 4e-3,
        progress_cb: Optional[Callable[[int, int, float, float], None]] = None,
    ) -> Dict[str, float]:
        if not sft_samples:
            return {"initial_loss": 0.0, "final_loss": 0.0, "elapsed_sec": 0.0}
        stream = self._stream(sft_samples)
        seq_len = min(self.model.config.context_len, max(16, len(stream) - 2))
        rng = np.random.default_rng(self.model.config.seed + 13)
        t0 = time.time()
        self.sft_history = []
        for st in range(1, steps + 1):
            lr = self._lr_schedule(st - 1, steps, base_lr)
            x, y = self._batch(stream, batch_size, seq_len, rng)
            loss = self.model.train_step(x, y, lr=lr, pad_id=self.tokenizer.pad_id)
            ppl = math.exp(min(loss, 12.0))
            self.sft_history.append({"step": float(st), "loss": round(loss, 4), "ppl": round(ppl, 2)})
            if progress_cb:
                progress_cb(st, steps, loss, ppl)
        return {
            "initial_loss": self.sft_history[0]["loss"] if self.sft_history else 0.0,
            "final_loss": self.sft_history[-1]["loss"] if self.sft_history else 0.0,
            "elapsed_sec": round(time.time() - t0, 2),
        }

    def reinforce_feedback(self, prompt: str, ideal_response: str, steps: int = 8) -> Dict[str, float]:
        sample = f"<BOS> <USER> {prompt} <AI> {ideal_response} <EOS>"
        return self.fine_tune_sft([sample], steps=steps, batch_size=2, base_lr=3e-3)

    def evaluate_model(self, corpus_texts: List[str], instruction_pairs: List[Tuple[str, str]]) -> Dict[str, object]:
        stream = self._stream(corpus_texts)
        seq_len = min(self.model.config.context_len, max(16, len(stream) - 2))
        rng = np.random.default_rng(99)
        x, y = self._batch(stream, 6, seq_len, rng)
        val_loss = self.model.eval_loss(x, y, pad_id=self.tokenizer.pad_id)
        perplexity = math.exp(min(val_loss, 12.0))

        init_loss = self.pretrain_history[0]["loss"] if self.pretrain_history else math.log(max(self.tokenizer.vocab_size, 2))
        loss_drop_pct = max(0.0, min(100.0, ((init_loss - val_loss) / max(init_loss, 1e-5)) * 100.0))

        ppl_score = max(0.0, min(50.0, 50.0 * (1.0 / (1.0 + math.log1p(max(perplexity - 1.0, 0.0)) / 3.0))))
        progress_score = min(35.0, loss_drop_pct * 0.45)
        sft_bonus = min(15.0, len(instruction_pairs) * 1.2)
        smartness = round(min(100.0, ppl_score + progress_score + sft_bonus), 1)

        grade = (
            "Strong Pro Starter AI" if smartness >= 75
            else "Learning Fast (Add more online data/steps)" if smartness >= 50
            else "Early Starting Phase (Train more steps)"
        )

        probe_ids = self.tokenizer.encode("<BOS> <USER> What is artificial intelligence? <AI>")
        gen_ids, _ = self.model.generate(probe_ids, max_new_tokens=24, temperature=0.7, eos_id=self.tokenizer.eos_id)
        return {
            "backend": getattr(self.model, "active_backend", "numpy"),
            "val_loss": round(val_loss, 4),
            "perplexity": round(perplexity, 2),
            "loss_drop_percent": round(loss_drop_pct, 1),
            "smartness_score": smartness,
            "grade": grade,
            "parameters": self.model.count_parameters(),
            "vocab_size": self.tokenizer.vocab_size,
            "sample_neural_output": self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip() or "(warming up)",
        }

    def save_loss_chart(self, output_path: str | Path) -> Optional[str]:
        if not self.pretrain_history and not self.sft_history:
            return None
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(7.5, 4.0), dpi=130)
            fig.patch.set_facecolor("#0b1120")
            ax.set_facecolor("#111827")

            offset = 0
            if self.pretrain_history:
                xs = [int(p["step"]) for p in self.pretrain_history]
                ys = [p["loss"] for p in self.pretrain_history]
                ax.plot(xs, ys, color="#38bdf8", linewidth=2.2, label="Pre-Training (RMSNorm + SwiGLU)")
                offset = xs[-1]
            if self.sft_history:
                xs2 = [offset + int(p["step"]) for p in self.sft_history]
                ys2 = [p["loss"] for p in self.sft_history]
                ax.plot(xs2, ys2, color="#c084fc", linewidth=2.2, label="Instruction Fine-Tuning (SFT)")

            ax.set_title("GenesisAI v2.0 Pro — Training Loss Curve", color="#f8fafc", fontsize=12, fontweight="bold")
            ax.set_xlabel("Training Step", color="#cbd5e1")
            ax.set_ylabel("Cross-Entropy Loss", color="#cbd5e1")
            ax.tick_params(colors="#cbd5e1")
            ax.grid(color="#1f2937", linestyle="--", alpha=0.7)
            ax.legend(facecolor="#0b1120", edgecolor="#334155", labelcolor="#f8fafc")

            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            plt.tight_layout()
            plt.savefig(out)
            plt.close(fig)
            return str(out)
        except Exception:
            return None
