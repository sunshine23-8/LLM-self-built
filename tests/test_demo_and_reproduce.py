from pathlib import Path
from types import SimpleNamespace
import torch

from scripts.demo import solve_question
from scripts.reproduce import build_pipeline_steps
from src.inference.generator import AutoregressiveGenerator
from src.model.config import ModelConfig
from src.model.transformer import DecoderOnlyLM
from src.tokenizer.bpe import ByteLevelBPETokenizer


def _tiny_tokenizer() -> ByteLevelBPETokenizer:
    tok = ByteLevelBPETokenizer()
    tok.train(["1 + 1 = 2 <think> 1+1=2 </think> #### 2"], vocab_size=300)
    return tok


def test_demo_solve_question_greedy_and_maj():
    tok = _tiny_tokenizer()
    cfg = ModelConfig(vocab_size=tok.vocab_size, block_size=64, d_model=32, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=64, dtype="float32")
    model = DecoderOnlyLM(cfg).eval()
    gen = AutoregressiveGenerator(model, pad_token_id=tok.token_to_id("<|pad|>"), eos_token_id=tok.token_to_id("<|eos|>"))

    out_greedy = solve_question("1 + 1 = ?", gen, tok, strategy="greedy", max_new_tokens=8)
    assert "answer" in out_greedy and "think" in out_greedy
    assert out_greedy["strategy"] == "greedy"

    out_maj = solve_question("1 + 1 = ?", gen, tok, strategy="maj@k", k=2, max_new_tokens=8)
    assert out_maj["strategy"] == "maj@k (K=2)"
    assert len(out_maj["candidates_answers"]) == 2


def test_reproduce_pipeline_steps():
    args = SimpleNamespace(
        config=Path("configs/compact_12gb.yaml"),
        out_root=Path("artifacts"),
        hf_dataset="HuggingFaceFW/fineweb-2",
        hf_subset="vie_Latn",
        input_jsonl=None,
        max_pack_samples=300000,
        pretrain_steps=5000,
        sft_steps=2000,
        sft_dataset="gsm8k",
        eval_dataset="gsm8k",
        eval_limit=0,
        quick=False,
        skip_tests=False,
        skip_tokenizer=False,
        skip_pack=False,
        skip_pretrain=False,
        skip_sft=False,
    )
    steps = build_pipeline_steps(args)
    assert len(steps) == 6
    assert "scripts/train_cot_sft.py" in steps[4][1]
    assert "2000" in steps[4][1]
