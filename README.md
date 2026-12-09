# Vietnamese Next-Word Prediction with Transformer

Hệ thống dự đoán từ tiếp theo (**Top-3 Next-Word Prediction**) và gợi ý hoàn thiện câu (**Sentence Completion**) cho tiếng Việt, triển khai và đối chiếu 3 kiến trúc: **LSTM Baseline**, **Mini-GPT** (tự cài đặt từ đầu) và **Vietnamese GPT-2** (fine-tune).

## 1. Cài đặt môi trường

```bash
git clone https://github.com/dwqocthanh/vietnamese-predict-next-word-transformer.git
cd vietnamese-predict-next-word-transformer

python3 -m venv .venv
source .venv/bin/activate
# Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 2. Chạy Demo & Suy luận

- **Tải trọng số mô hình** (từ Hugging Face Hub hoặc giải nén `model_final.zip` vào `models/final/`):
  ```bash
  export HF_TOKEN="token-read-cua-ban"
  python -m src.download_model --repo dwqocthanh/vi-next-word-ft --out models/final
  ```
- **Khởi chạy Web Demo (Gradio):**
  ```bash
  python app/app.py
  # Truy cập http://127.0.0.1:7860
  ```
- **Chạy thử qua Terminal (CLI):**
  ```bash
  python -m src.predict models/final
  ```

## 3. Huấn luyện lại với bộ dữ liệu mới

Pipeline chuẩn bị dữ liệu được điều phối thống nhất qua **`src/config.py`** (chung mức trần `MAX_TRAIN_MB = 70` MB cho tập `train`) với 3 chế độ tự động:

1. **Dùng trực tiếp dataset Hugging Face:** Điền tên repo vào `HF_DATASET` (ví dụ `"vietgpt/binhvq_news_vi"`), hệ thống stream trực tiếp mà không cần tải cả kho dữ liệu.
2. **Dùng văn phong tự chuẩn bị:** Để trống `HF_DATASET = ""` và đặt các file `.txt` vào `data/raw/` (hỗ trợ quét đệ quy mọi thư mục con).
3. **Tự động lọc theo tác giả / thể loại:** Khi `HF_DATASET = ""` và `data/raw/` đang trống, `src/fetch_corpus.py` tự động lọc lần lượt danh sách tác giả/chủ đề trong `STYLE_QUERY` từ `tmnam20/Vietnamese-Book-Corpus` và lưu thành các file `.txt` vào `data/raw/`.

Sau khi chọn nguồn dữ liệu trong `src/config.py`, chạy tuần tự:

```bash
# 1. Thu thập (nếu cần), làm sạch & chia tập train/val/test theo file (90/5/5)
python -m src.data_prep

# 2. Huấn luyện tokenizer SentencePiece 8k (cho LSTM & Mini-GPT)
python -m src.tokenizer_compare --train --hf

# 3. Huấn luyện mô hình từ đầu (Hướng A)
python -m src.run_scratch --model lstm --steps 3000 --batch 64 --lr 2e-3
python -m src.run_scratch --model gpt  --steps 4000 --batch 64 --lr 6e-4

# 4. Đánh giá Zero-shot & Fine-tune GPT-2 tiếng Việt (Hướng B)
python -m src.finetune --model chronopt-research/vietnamese-gpt2-base --zero-shot-only --name zs_chronopt
python -m src.finetune --steps 4000 --batch 16 --block 256 --lr 1e-4 --eval-every 250 --out models/final

# 5. Xuất biểu đồ & bảng so sánh kết quả
python -m src.plot_curves lstm gpt
python -m src.compare
```

## 4. Kiểm thử

```bash
pytest -q                          # Kiểm thử tự động toàn bộ module
python -m src.check_golden         # Kiểm tra tính tái lập đầu ra Top-3
```

## 5. Ghi chú bản quyền

Ngữ liệu huấn luyện và trọng số mô hình chỉ phục vụ mục đích học tập và nghiên cứu, không phân phối lại trong mã nguồn.
