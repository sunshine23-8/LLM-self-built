import argparse
from pathlib import Path
import sys

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets import load_dataset
import torch
from torch.utils.data import DataLoader
from src.data.cot_dataset import CoTSFTDataset, cot_collate_fn, mix_sft_examples, normalize_sft_example
from src.data.leakage_filter import LeakageFilter
from src.model.config import ModelConfig
from src.model.transformer import DecoderOnlyLM
from src.tokenizer.bpe import ByteLevelBPETokenizer
from src.training.trainer import TrainConfig, Trainer


def _load_vi_gsm8k() -> list[dict]:
    raw_train = list(load_dataset("hllj/vi_gsm8k", split="train"))
    try:
        test_qs = [str(r["question"]) for r in load_dataset("hllj/vi_gsm8k", split="test") if r.get("question")]
    except Exception:
        test_qs = []
    normalized = [ex for r in raw_train if (ex := normalize_sft_example(r, "vi_gsm8k")) is not None]
    if test_qs:
        flt = LeakageFilter(test_qs, jaccard_threshold=0.80, ngram_n=5)
        normalized, stats = flt.filter_records(normalized, question_key="question")
        print(f"vi_gsm8k anti-leakage stats: {stats}")
    return normalized


def _load_vi_alpaca() -> list[dict]:
    raw_train = list(load_dataset("bkai-foundation-models/vi-alpaca", split="train"))
    return [ex for r in raw_train if (ex := normalize_sft_example(r, "vi_alpaca")) is not None]


def load_sft_examples(preset: str, max_samples: int = 0) -> list[dict]:
    if preset == "vi_gsm8k":
        normalized = _load_vi_gsm8k()
    elif preset == "vi_alpaca":
        normalized = _load_vi_alpaca()
    elif preset == "vi_mixed":
        cot_examples = _load_vi_gsm8k()
        chat_examples = _load_vi_alpaca()
        normalized = mix_sft_examples(cot_examples, chat_examples, seed=42)
        print(f"vi_mixed balanced count: {len(cot_examples):,} vi_gsm8k + {len(normalized) - len(cot_examples):,} vi_alpaca")
    else:
        gsm_train = list(load_dataset("openai/gsm8k", "main", split="train"))
        gsm_test_qs = [row["question"] for row in load_dataset("openai/gsm8k", "main", split="test")]
        flt = LeakageFilter(gsm_test_qs, jaccard_threshold=0.80, ngram_n=5)
        normalized, stats = flt.filter_records(gsm_train, question_key="question")
        print(f"CoT SFT anti-leakage stats: {stats}")

    if max_samples > 0:
        normalized = normalized[:max_samples]
    print(f"Loaded {len(normalized):,} SFT examples for dataset='{preset}'.")
    return normalized


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CoT / Instruction SFT for Self-Built LLM")
    parser.add_argument("--config", type=Path, default=Path("configs/compact_12gb.yaml"))
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("artifacts/tokenizer"))
    parser.add_argument("--init-ckpt", type=Path, required=True, help="Path to pre-train or mid-train checkpoint")
    parser.add_argument("--dataset", choices=["vi_gsm8k", "vi_alpaca", "vi_mixed", "gsm8k"], default="vi_mixed")
    parser.add_argument("--max-samples", type=int, default=0, help="0 uses all training examples")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/cot_sft"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=1500)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--save-interval", type=int, default=500)
    args = parser.parse_args()

    cfg = ModelConfig.from_yaml(args.config)
    tok = ByteLevelBPETokenizer.load(args.tokenizer_dir)
    clean_train = load_sft_examples(args.dataset, max_samples=args.max_samples)

    ds = CoTSFTDataset(clean_train, tok, max_seq_len=cfg.block_size)
    pad_id = tok.token_to_id("<|pad|>")
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=lambda b: cot_collate_fn(b, pad_id))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DecoderOnlyLM(cfg).to(device)
    ckpt = torch.load(args.init_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])

    tcfg = TrainConfig(
        lr=args.lr,
        min_lr=args.lr * 0.1,
        warmup_steps=max(20, int(0.05 * args.max_steps)),
        max_steps=args.max_steps,
        grad_accum_steps=args.grad_accum,
        amp_dtype=cfg.dtype if device == "cuda" else "float32",
        gradient_checkpointing=True,
        save_interval=args.save_interval,
        out_dir=args.out_dir,
    )
    trainer = Trainer(model, tcfg, loader, causal_shift=True)
    trainer.train()
    print("CoT SFT complete!")


if __name__ == "__main__":
    main()
