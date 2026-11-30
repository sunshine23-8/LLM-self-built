# LLM-self-built: Reasoning LLM from Scratch

Hệ thống Mô hình Ngôn ngữ Lớn (LLM) tự xây dựng từ đầu (*from scratch*) bằng PyTorch thuần, tối ưu hóa cho huấn luyện trên đơn GPU (NVIDIA T4 16GB / RTX 3060 / RTX 4090) kết hợp cơ chế suy luận Chain-of-Thought (CoT) và Test-Time Compute Scaling.

## Cài đặt Môi trường

```bash
git clone https://github.com/sunshine23-8/LLM-self-built.git
cd LLM-self-built
pip install -e ".[dev,demo]"
```

## Tái lập Kết quả Một Lệnh (One-Click Run)

Chạy toàn bộ pipeline từ kiểm thử đơn vị, huấn luyện Tokenizer, đóng gói dữ liệu, Pre-train (5.000 steps), CoT SFT (2.000 steps) đến đánh giá GSM8K Test:

```bash
python scripts/reproduce.py
```

Các tùy chọn hữu ích:
- Xem trước các lệnh mà không chạy (`--dry-run`):
  ```bash
  python scripts/reproduce.py --dry-run
  ```
- Chạy thử nhanh (smoke test với số bước nhỏ):
  ```bash
  python scripts/reproduce.py --quick
  ```

## Trình diễn Demo Tương tác

### 1. Demo qua Terminal
```bash
python scripts/demo.py --mode terminal --ckpt artifacts/cot_sft/step_002000.pt --strategy maj@k --k 8
```

### 2. Demo Giao diện Web (Gradio)
```bash
python scripts/demo.py --mode gradio --ckpt artifacts/cot_sft/step_002000.pt --strategy maj@k --k 8
```
*(Nếu chạy trên Google Colab, thêm cờ `--share` để tạo đường dẫn công khai.)*

## Chạy Từng Bước Thủ Công

1. **Kiểm thử đơn vị**: `python -m pytest -q`
2. **Huấn luyện Tokenizer**: `python scripts/train_tokenizer.py --vocab-size 16384`
3. **Đóng gói dữ liệu Pre-train**: `python scripts/pack_data.py --hf-dataset HuggingFaceFW/fineweb-2 --hf-subset vie_Latn`
4. **Pre-training (5.000 steps)**: `python scripts/train_core.py --train-bin data/train.bin --max-steps 5000`
5. **CoT SFT (2.000 steps)**: `python scripts/train_cot_sft.py --init-ckpt artifacts/pretrain/step_005000.pt --dataset gsm8k --max-steps 2000`
6. **Đánh giá GSM8K**: `python scripts/eval_gsm8k.py --sft-ckpt artifacts/cot_sft/step_002000.pt --dataset gsm8k`

## Cấu Hình Phần Cứng Mục Tiêu

| Cấu hình | Tham số | VRAM Huấn luyện | Phần cứng phù hợp |
|---|---|---|---|
| **Compact Profile** | **~43.8M** | ~5.5 – 7.5 GB | Google Colab T4 (16GB), RTX 3060 (12GB) |
| **Standard Profile** | **~197.2M** | ~12 – 16 GB | Google Colab L4 (24GB), RTX 4090 (24GB) |

## Tài Liệu Dự Án

- **Báo cáo khoa học**: [docs/report/main.pdf](docs/report/main.pdf)
- **Lộ trình từng bước chi tiết**: [ROADMAP.md](ROADMAP.md)
- **Đặc tả kiến trúc hệ thống**: [specs/001-llm-reasoning-system/spec.md](specs/001-llm-reasoning-system/spec.md)
- **Kế hoạch triển khai Core LLM & KV Cache**: [docs/superpowers/plans/2026-11-10-core-llm-kv-cache.md](docs/superpowers/plans/2026-11-10-core-llm-kv-cache.md)
- **Kế hoạch triển khai Track C (Reasoning & Scaling)**: [docs/superpowers/plans/2026-11-10-track-c-reasoning-scaling.md](docs/superpowers/plans/2026-11-10-track-c-reasoning-scaling.md)
