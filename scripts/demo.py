import argparse
from pathlib import Path
import sys
from typing import Any

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.data.cot_dataset import format_cot_prompt
from src.eval.gsm8k_eval import extract_gsm8k_prediction
from src.inference.generator import AutoregressiveGenerator
from src.inference.scaling import CandidateChain, TestTimeScaler, majority_vote
from src.inference.scorer import HeuristicCoTScorer
from src.model.config import ModelConfig
from src.model.transformer import DecoderOnlyLM
from src.tokenizer.bpe import ByteLevelBPETokenizer


def load_model_and_tokenizer(
    config_path: Path,
    tokenizer_dir: Path,
    ckpt_path: Path,
    device: str | None = None,
) -> tuple[DecoderOnlyLM, ByteLevelBPETokenizer, AutoregressiveGenerator, torch.device]:
    """Load model weights, tokenizer, and autoregressive generator."""
    resolved_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg = ModelConfig.from_yaml(config_path)
    tok = ByteLevelBPETokenizer.load(tokenizer_dir)
    dtype = getattr(torch, cfg.dtype) if resolved_device.type == "cuda" else torch.float32

    model = DecoderOnlyLM(cfg).to(device=resolved_device, dtype=dtype)
    ckpt = torch.load(ckpt_path, map_location=resolved_device, weights_only=True)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()

    gen = AutoregressiveGenerator(
        model,
        pad_token_id=tok.token_to_id("<|pad|>"),
        eos_token_id=tok.token_to_id("<|eos|>"),
    )
    return model, tok, gen, resolved_device


def _split_think_and_answer(text: str) -> tuple[str, str | None]:
    pred, _, _ = extract_gsm8k_prediction(text)
    think = ""
    if "<think>" in text:
        after_open = text.split("<think>", 1)[1]
        think = after_open.split("</think>", 1)[0].strip() if "</think>" in after_open else after_open.strip()
    return think, pred


def solve_question(
    question: str,
    generator: AutoregressiveGenerator,
    tokenizer: ByteLevelBPETokenizer,
    strategy: str = "greedy",
    k: int = 8,
    temperature: float = 0.7,
    top_p: float = 0.95,
    repetition_penalty: float = 1.05,
    max_new_tokens: int = 512,
) -> dict[str, Any]:
    """Run single-question CoT inference with Greedy, Maj@K, or BoN@K."""
    prompt = format_cot_prompt(question.strip())
    prompt_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)

    if strategy == "greedy" or k <= 1:
        res = generator.generate(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_p=1.0,
            repetition_penalty=1.0,
            use_cache=True,
        )
        gen_ids = [i for i in res.sequences[0, res.prompt_len :].tolist() if i != generator.pad_token_id]
        raw_text = tokenizer.decode(gen_ids, skip_special_tokens=False)
        think, answer = _split_think_and_answer(raw_text)
        return {
            "strategy": "greedy",
            "answer": answer or "(không trích xuất được đáp án)",
            "think": think or raw_text,
            "raw_text": raw_text,
            "ttft_ms": res.ttft_ms,
            "tokens_per_sec": res.tokens_per_sec,
            "generated_tokens": res.generated_tokens,
        }

    scaler = TestTimeScaler(generator, tokenizer, HeuristicCoTScorer(), max_batch_k=min(k, 8))
    res = generator.generate(
        prompt_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        use_cache=True,
        num_return_sequences=k,
    )
    candidates: list[CandidateChain] = [
        scaler._to_candidate(res.sequences[i], res.prompt_len, res.token_logprobs[i])
        for i in range(k)
    ]

    if strategy == "bon@k":
        best = max(candidates, key=lambda c: (c.heuristic_score, c.mean_logprob))
        answer = best.extracted_answer
        think = best.think_text or best.text
        raw_text = best.text
    else:
        answer = majority_vote(candidates)
        matching = [c for c in candidates if c.extracted_answer == answer]
        best = max(matching or candidates, key=lambda c: c.mean_logprob)
        think = best.think_text or best.text
        raw_text = best.text

    return {
        "strategy": f"{strategy} (K={k})",
        "answer": answer or "(không trích xuất được đáp án)",
        "think": think,
        "raw_text": raw_text,
        "ttft_ms": res.ttft_ms,
        "tokens_per_sec": res.tokens_per_sec,
        "generated_tokens": res.generated_tokens,
        "candidates_answers": [c.extracted_answer for c in candidates],
    }


def run_terminal_demo(
    generator: AutoregressiveGenerator,
    tokenizer: ByteLevelBPETokenizer,
    args: argparse.Namespace,
) -> None:
    """Interactive terminal REPL for reasoning demo."""
    print("=" * 60)
    print("LLM-self-built Interactive Reasoning Demo (Terminal)")
    print(f"Strategy: {args.strategy} | K={args.k} | T={args.temperature} | max_new_tokens={args.max_new_tokens}")
    print("Nhập câu hỏi (gõ 'exit' hoặc 'quit' để thoát):")
    print("=" * 60)

    while True:
        try:
            question = input("\nCâu hỏi > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nĐã thoát demo.")
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            print("Đã thoát demo.")
            break

        out = solve_question(
            question,
            generator,
            tokenizer,
            strategy=args.strategy,
            k=args.k,
            temperature=args.temperature,
            top_p=args.top_p,
            max_new_tokens=args.max_new_tokens,
        )
        print("\n--- Suy luận (<think>) ---")
        print(out["think"])
        print("\n--- Đáp án ---")
        print(out["answer"])
        print(
            f"\n[Hiệu năng] {out['tokens_per_sec']:.1f} tok/s | "
            f"TTFT: {out['ttft_ms']:.1f} ms | "
            f"Tokens: {out['generated_tokens']}"
        )


def run_gradio_demo(
    generator: AutoregressiveGenerator,
    tokenizer: ByteLevelBPETokenizer,
    args: argparse.Namespace,
) -> None:
    """Launch Gradio web UI for interactive reasoning demo."""
    try:
        import gradio as gr
    except ImportError as exc:
        raise ImportError(
            "Chưa cài đặt gradio. Hãy chạy: pip install gradio (hoặc pip install -e '.[demo]')"
        ) from exc

    def _infer(question: str, strategy: str, k: int, temperature: float, max_tokens: int) -> tuple[str, str, str]:
        if not question.strip():
            return "", "", "Vui lòng nhập câu hỏi."
        out = solve_question(
            question,
            generator,
            tokenizer,
            strategy=strategy,
            k=int(k),
            temperature=float(temperature),
            top_p=args.top_p,
            max_new_tokens=int(max_tokens),
        )
        stats = (
            f"Chiến lược: {out['strategy']} | "
            f"Tốc độ: {out['tokens_per_sec']:.1f} tok/s | "
            f"TTFT: {out['ttft_ms']:.1f} ms | "
            f"Số token sinh: {out['generated_tokens']}"
        )
        if "candidates_answers" in out:
            stats += f"\nĐáp án các nhánh: {out['candidates_answers']}"
        return str(out["answer"]), str(out["think"]), stats

    with gr.Blocks(title="LLM-self-built Reasoning Demo") as demo:
        gr.Markdown("# LLM-self-built: Demo Suy luận CoT & Test-Time Scaling")
        with gr.Row():
            with gr.Column(scale=1):
                question_box = gr.Textbox(
                    label="Câu hỏi / Bài toán",
                    placeholder="Ví dụ: Janet's ducks lay 16 eggs per day...",
                    lines=4,
                )
                strategy_dd = gr.Dropdown(
                    choices=["greedy", "maj@k", "bon@k"],
                    value=args.strategy,
                    label="Chiến lược suy luận",
                )
                k_slider = gr.Slider(minimum=1, maximum=16, step=1, value=args.k, label="Số nhánh K (Maj@K / BoN@K)")
                temp_slider = gr.Slider(minimum=0.1, maximum=1.2, step=0.05, value=args.temperature, label="Temperature")
                max_tok_slider = gr.Slider(minimum=64, maximum=1024, step=64, value=args.max_new_tokens, label="Max New Tokens")
                submit_btn = gr.Button("Giải bài toán", variant="primary")

            with gr.Column(scale=1):
                answer_out = gr.Textbox(label="Đáp án cuối cùng", lines=2)
                think_out = gr.Textbox(label="Chuỗi suy luận (<think>...</think>)", lines=10)
                stats_out = gr.Textbox(label="Thông số hiệu năng", lines=3)

        submit_btn.click(
            fn=_infer,
            inputs=[question_box, strategy_dd, k_slider, temp_slider, max_tok_slider],
            outputs=[answer_out, think_out, stats_out],
        )

    demo.launch(share=args.share, server_port=args.port)


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Demo for LLM-self-built (Terminal / Gradio)")
    parser.add_argument("--mode", choices=["terminal", "gradio"], default="terminal")
    parser.add_argument("--config", type=Path, default=Path("configs/compact_12gb.yaml"))
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("artifacts/tokenizer"))
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to model checkpoint (.pt)")
    parser.add_argument("--strategy", choices=["greedy", "maj@k", "bon@k"], default="greedy")
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--share", action="store_true", help="Create public Gradio link (for Colab)")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    if not args.ckpt.exists():
        raise FileNotFoundError(f"Checkpoint không tồn tại: {args.ckpt}")

    _, tokenizer, generator, device = load_model_and_tokenizer(args.config, args.tokenizer_dir, args.ckpt)
    print(f"Loaded model from {args.ckpt} on {device}")

    if args.mode == "gradio":
        run_gradio_demo(generator, tokenizer, args)
    else:
        run_terminal_demo(generator, tokenizer, args)


if __name__ == "__main__":
    main()
