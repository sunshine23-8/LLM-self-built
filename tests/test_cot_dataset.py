import torch
from src.data.cot_dataset import (
    CoTSFTDataset,
    clean_gsm8k_reasoning_and_answer,
    cot_collate_fn,
    format_chat_response,
    format_cot_prompt,
    format_cot_response,
    mix_sft_examples,
    normalize_sft_example,
)
from src.tokenizer.bpe import ByteLevelBPETokenizer


def test_clean_gsm8k_strips_calculator_tags_and_splits_answer():
    raw = "She sold 48/2 = <<48/2=24>>24 clips.\nTotal = 48+24 = <<48+24=72>>72.\n#### 72"
    reasoning, final_ans = clean_gsm8k_reasoning_and_answer(raw)
    assert "<<" not in reasoning
    assert "48/2 = 24 clips." in reasoning
    assert final_ans == "72"


def test_cot_sft_dataset_masks_prompt_tokens_only():
    tok = ByteLevelBPETokenizer()
    examples = [
        {"question": "What is 2 + 3?", "reasoning": "2 + 3 = 5", "final_answer": "5"},
        {"question": "What is 10 - 4?", "reasoning": "10 - 4 = 6", "final_answer": "6"},
    ]
    tok.train([format_cot_prompt(e["question"]) + format_cot_response(e["reasoning"], e["final_answer"]) for e in examples], vocab_size=300)

    ds = CoTSFTDataset(examples, tok, max_seq_len=512)
    assert len(ds) == 2

    prompt_len = len(tok.encode(format_cot_prompt(examples[0]["question"])))
    ids0, labels0 = ds[0]
    assert torch.all(labels0[:prompt_len] == -100)
    assert torch.equal(labels0[prompt_len:], ids0[prompt_len:])
    assert ids0[-1].item() == tok.token_to_id("<|eos|>")

    batch_ids, batch_labels = cot_collate_fn([ds[0], ds[1]], pad_token_id=tok.token_to_id("<|pad|>"))
    assert batch_ids.shape == batch_labels.shape
    assert batch_labels[1, -1].item() == -100 or batch_ids[1, -1].item() == tok.token_to_id("<|eos|>")


def test_normalize_sft_example_and_chat_response():
    vi_gsm = normalize_sft_example(
        {"question": "Lan có 2 quả táo, thêm 3 quả. Hỏi tổng?", "explanation": "2 + 3 = 5", "answer": "5"},
        preset="vi_gsm8k",
    )
    assert vi_gsm == {"question": "Lan có 2 quả táo, thêm 3 quả. Hỏi tổng?", "reasoning": "2 + 3 = 5", "final_answer": "5"}

    vi_alp = normalize_sft_example(
        {"instruction": "Dịch sang tiếng Anh", "input": "Xin chào", "output": "Hello"},
        preset="vi_alpaca",
    )
    assert vi_alp == {"question": "Dịch sang tiếng Anh\nXin chào", "response": "Hello"}

    tok = ByteLevelBPETokenizer()
    tok.train([format_cot_prompt(vi_alp["question"]) + format_chat_response(vi_alp["response"])], vocab_size=300)
    ds = CoTSFTDataset([vi_alp], tok, max_seq_len=512)
    assert len(ds) == 1
    ids, labels = ds[0]
    prompt_len = len(tok.encode(format_cot_prompt(vi_alp["question"])))
    assert torch.all(labels[:prompt_len] == -100)
    assert torch.equal(labels[prompt_len:], ids[prompt_len:])


def test_mix_sft_examples_balances_one_to_one():
    cot = [{"question": f"q{i}", "reasoning": "r", "final_answer": "1"} for i in range(3)]
    chat = [{"question": f"c{i}", "response": "ok"} for i in range(10)]
    mixed = mix_sft_examples(cot, chat, seed=42)
    assert len(mixed) == 6
    assert sum(1 for item in mixed if "final_answer" in item) == 3
    assert sum(1 for item in mixed if "response" in item) == 3
