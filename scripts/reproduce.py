import argparse
from pathlib import Path
import subprocess
import sys


def build_pipeline_steps(args: argparse.Namespace) -> list[tuple[str, list[str]]]:
    """Build ordered reproduction pipeline commands."""
    py = sys.executable
    steps: list[tuple[str, list[str]]] = []

    if not args.skip_tests:
        steps.append(("1. Kiểm thử đơn vị (pytest)", [py, "-m", "pytest", "-q"]))

    tok_dir = args.out_root / "tokenizer"
    train_bin = args.out_root / "data" / "train.bin"
    pretrain_dir = args.out_root / "pretrain"
    sft_dir = args.out_root / "cot_sft"
    eval_dir = args.out_root / "gsm8k_eval"

    if not args.skip_tokenizer:
        ts_samples = 2000 if args.quick else 50000
        gsm_samples = 500 if args.quick else 7473
        steps.append(
            (
                "2. Huấn luyện Byte-Level BPE Tokenizer",
                [
                    py,
                    "scripts/train_tokenizer.py",
                    "--vocab-size",
                    "16384",
                    "--tinystories-samples",
                    str(ts_samples),
                    "--gsm8k-samples",
                    str(gsm_samples),
                    "--output-dir",
                    str(tok_dir),
                ],
            )
        )

    if not args.skip_pack:
        pack_cmd = [
            py,
            "scripts/pack_data.py",
            "--tokenizer-dir",
            str(tok_dir),
            "--output-bin",
            str(train_bin),
        ]
        local_jsonl = Path("vietnamese_data.jsonl")
        if args.input_jsonl is not None:
            pack_cmd.extend(["--input-jsonl", str(args.input_jsonl)])
        elif local_jsonl.exists() and args.quick:
            pack_cmd.extend(["--input-jsonl", str(local_jsonl)])
        else:
            pack_cmd.extend(
                [
                    "--hf-dataset",
                    args.hf_dataset,
                    "--hf-subset",
                    args.hf_subset,
                    "--max-samples",
                    str(1000 if args.quick else args.max_pack_samples),
                ]
            )
        steps.append(("3. Đóng gói dữ liệu Pre-train (uint16)", pack_cmd))

    pretrain_steps = 50 if args.quick else args.pretrain_steps
    sft_steps = 50 if args.quick else args.sft_steps
    eval_limit = 20 if args.quick else args.eval_limit

    if not args.skip_pretrain:
        steps.append(
            (
                f"4. Tiền huấn luyện Core LLM ({pretrain_steps} steps)",
                [
                    py,
                    "scripts/train_core.py",
                    "--config",
                    str(args.config),
                    "--train-bin",
                    str(train_bin),
                    "--out-dir",
                    str(pretrain_dir),
                    "--max-steps",
                    str(pretrain_steps),
                ],
            )
        )

    if not args.skip_sft:
        init_ckpt = pretrain_dir / f"step_{pretrain_steps:06d}.pt"
        steps.append(
            (
                f"5. Tinh chỉnh CoT SFT ({sft_steps} steps)",
                [
                    py,
                    "scripts/train_cot_sft.py",
                    "--config",
                    str(args.config),
                    "--tokenizer-dir",
                    str(tok_dir),
                    "--init-ckpt",
                    str(init_ckpt),
                    "--dataset",
                    args.sft_dataset,
                    "--out-dir",
                    str(sft_dir),
                    "--max-steps",
                    str(sft_steps),
                ],
            )
        )

    sft_ckpt = sft_dir / f"step_{sft_steps:06d}.pt"
    steps.append(
        (
            "6. Đánh giá Test-Time Scaling trên GSM8K",
            [
                py,
                "scripts/eval_gsm8k.py",
                "--config",
                str(args.config),
                "--tokenizer-dir",
                str(tok_dir),
                "--sft-ckpt",
                str(sft_ckpt),
                "--dataset",
                args.eval_dataset,
                "--out-dir",
                str(eval_dir),
                "--limit",
                str(eval_limit),
            ],
        )
    )
    return steps


def main() -> None:
    parser = argparse.ArgumentParser(description="One-click reproduction pipeline for LLM-self-built")
    parser.add_argument("--config", type=Path, default=Path("configs/compact_12gb.yaml"))
    parser.add_argument("--out-root", type=Path, default=Path("artifacts"))
    parser.add_argument("--hf-dataset", type=str, default="HuggingFaceFW/fineweb-2")
    parser.add_argument("--hf-subset", type=str, default="vie_Latn")
    parser.add_argument("--input-jsonl", type=Path, default=None)
    parser.add_argument("--max-pack-samples", type=int, default=300000)
    parser.add_argument("--pretrain-steps", type=int, default=5000)
    parser.add_argument("--sft-steps", type=int, default=2000)
    parser.add_argument("--sft-dataset", choices=["vi_gsm8k", "vi_alpaca", "vi_mixed", "gsm8k"], default="gsm8k")
    parser.add_argument("--eval-dataset", choices=["vi_gsm8k", "gsm8k"], default="gsm8k")
    parser.add_argument("--eval-limit", type=int, default=0, help="0 = full 1,319 GSM8K test questions")
    parser.add_argument("--quick", action="store_true", help="Run a fast smoke pipeline with reduced steps")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing")
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--skip-tokenizer", action="store_true")
    parser.add_argument("--skip-pack", action="store_true")
    parser.add_argument("--skip-pretrain", action="store_true")
    parser.add_argument("--skip-sft", action="store_true")
    args = parser.parse_args()

    steps = build_pipeline_steps(args)
    for title, cmd in steps:
        print("=" * 60)
        print(f"[RUN] {title}")
        print(" ".join(cmd))
        print("=" * 60)
        if not args.dry_run:
            subprocess.run(cmd, check=True)

    print("\nHoàn tất pipeline tái lập kết quả!")


if __name__ == "__main__":
    main()
