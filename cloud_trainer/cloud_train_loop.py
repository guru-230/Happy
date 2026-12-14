#!/usr/bin/env python3
"""
GenesisAI Studio v4.0 Cloud-Sync Pro — Headless Cloud Trainer
Runs on:
  - Google Colab (Free T4 GPU)
  - Kaggle Notebooks (Free T4/P100 GPU)
  - GitHub Actions (Free 24/7 Scheduled Cloud Runs)
  - Any Linux Cloud VM

Automatically harvests free online data, resumes from previous checkpoint (if present)
so the AI gets smarter across every cycle, trains with PyTorch GPU (or NumPy fallback),
evaluates Smartness Score, and packages `genesis_cloud_model.zip` ready to pull to your laptop!
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.data_harvester import DatasetManager
from core.hardware import detect_hardware
from core.tokenizer import BPETokenizer
from core.trainer import ModernAITrainer
from core.transformer_modern import MODEL_PRESETS, ModelConfig, NumPyModernLM, build_modern_lm


DEFAULT_CLOUD_TOPICS = [
    "Artificial intelligence",
    "India",
    "Cybersecurity",
    "Python programming language",
    "Computer science",
    "World geography",
]


def package_model_zip(model_dir: Path, zip_out: Path) -> Path:
    zip_out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_out, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(model_dir.rglob("*")):
            if f.is_file():
                zf.write(f, f.relative_to(model_dir))
    return zip_out


def run_cloud_cycle(
    out_dir: Path,
    topics: list[str],
    preset: str = "starter",
    pretrain_steps: int = 80,
    sft_steps: int = 50,
    cycles: int = 1,
    online: bool = True,
    ai_mode: str = "autonomous",
) -> dict:
    hw = detect_hardware()
    print(f"[Cloud Trainer] Hardware: {hw['device']} | GPU: {hw['gpu_name']} | Cores: {hw['cpu_cores']}")
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = DatasetManager(ai_mode=ai_mode)
    # Load existing corpus if resuming
    ds_file = out_dir / "dataset.json"
    if ds_file.exists():
        old = json.loads(ds_file.read_text(encoding="utf-8"))
        dataset.raw_texts = old.get("raw_texts", [])
        dataset.instruction_pairs = [tuple(x) for x in old.get("instruction_pairs", [])]
        print(f"[Cloud Trainer] Resumed existing dataset ({len(dataset.raw_texts)} docs, {len(dataset.instruction_pairs)} Q&A).")
    else:
        dataset.load_starter_data()

    if online:
        for topic in topics:
            print(f"[Cloud Trainer] Harvesting free online data for '{topic}'...")
            for line in dataset.auto_harvest_all(topic, include_hf=(topic == topics[0])):
                print("  ", line)

    stats = dataset.clean_and_analyze()
    print(f"[Cloud Trainer] Clean corpus: {stats}")

    tok_file = out_dir / "tokenizer.json"
    cfg_file = out_dir / "config.json"

    if tok_file.exists() and cfg_file.exists():
        print("[Cloud Trainer] Resuming existing checkpoint weights & tokenizer...")
        tokenizer = BPETokenizer.load(tok_file)
        cfg_raw = json.loads(cfg_file.read_text(encoding="utf-8"))
        saved_backend = cfg_raw.pop("saved_backend", "numpy")
        if saved_backend == "numpy" and (out_dir / "weights.npz").exists():
            model = NumPyModernLM.load(out_dir)
        else:
            model = build_modern_lm(ModelConfig.from_dict(cfg_raw))
            if (out_dir / "weights.pt").exists():
                import torch  # type: ignore
                model.net.load_state_dict(torch.load(out_dir / "weights.pt", map_location=model.device))
    else:
        tokenizer = BPETokenizer()
        tokenizer.train(dataset.raw_texts, target_vocab_size=512)
        p = MODEL_PRESETS.get(preset, MODEL_PRESETS["starter"])
        cfg = ModelConfig(
            vocab_size=tokenizer.vocab_size,
            context_len=p["context_len"],
            d_model=p["d_model"],
            n_heads=p["n_heads"],
            n_layers=p["n_layers"],
            d_ff=p["d_ff"],
            ai_mode=ai_mode,
            model_name="GenesisAI-CloudPro",
        )
        model = build_modern_lm(cfg)
        print(f"[Cloud Trainer] Initialized new {model.count_parameters():,}-param model on {model.active_backend}.")

    trainer = ModernAITrainer(model, tokenizer)
    last_eval = {}

    for c in range(1, cycles + 1):
        print(f"\n[Cloud Trainer] === Training Cycle {c}/{cycles} ===")
        pre = trainer.pretrain(dataset.raw_texts, steps=pretrain_steps, batch_size=8, base_lr=5e-3)
        print(f"  Pre-train: {pre['initial_loss']} -> {pre['final_loss']} ({pre['elapsed_sec']}s)")
        sft = trainer.fine_tune_sft(dataset.formatted_sft_samples(), steps=sft_steps, batch_size=6, base_lr=3e-3)
        print(f"  SFT:       {sft['initial_loss']} -> {sft['final_loss']} ({sft['elapsed_sec']}s)")
        last_eval = trainer.evaluate_model(dataset.raw_texts, dataset.instruction_pairs)
        trainer.save_loss_chart(out_dir / "training_loss_curve.png")
        print(f"  Benchmark: Smartness {last_eval['smartness_score']}/100 | Val Loss {last_eval['val_loss']} | PPL {last_eval['perplexity']}")

        # Save checkpoint after every cycle so progress is never lost
        model.save(out_dir)
        tokenizer.save(tok_file)
        dataset.save_corpus(out_dir)
        (out_dir / "report.json").write_text(json.dumps(last_eval, indent=2), encoding="utf-8")

    zip_path = package_model_zip(out_dir, out_dir.parent / "genesis_cloud_model.zip")
    print(f"\n[Cloud Trainer] DONE! Packaged ready-to-pull model: {zip_path.resolve()}")
    return {"evaluation": last_eval, "zip_path": str(zip_path.resolve())}


def main() -> None:
    parser = argparse.ArgumentParser(description="GenesisAI Cloud Continuous Trainer")
    parser.add_argument("--out", default="cloud_model", help="Checkpoint output directory")
    parser.add_argument("--topics", default=",".join(DEFAULT_CLOUD_TOPICS), help="Comma-separated topics")
    parser.add_argument("--preset", default="starter", choices=list(MODEL_PRESETS.keys()))
    parser.add_argument("--pretrain-steps", type=int, default=80)
    parser.add_argument("--sft-steps", type=int, default=50)
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--offline", action="store_true", help="Skip online harvesting (for local test)")
    args = parser.parse_args()

    topics = [t.strip() for t in args.topics.split(",") if t.strip()]
    run_cloud_cycle(
        out_dir=Path(args.out),
        topics=topics,
        preset=args.preset,
        pretrain_steps=args.pretrain_steps,
        sft_steps=args.sft_steps,
        cycles=args.cycles,
        online=not args.offline,
    )


if __name__ == "__main__":
    main()
