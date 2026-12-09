import hashlib
import os
import re
import unicodedata
from pathlib import Path

from datasets import load_dataset

from src.config import MAX_TRAIN_MB, RAW_DIR

DEFAULT_LIT_REPO = "tmnam20/Vietnamese-Book-Corpus"


def slugify(text):
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    text = text.replace("đ", "d").replace("Đ", "D").lower()
    return re.sub(r"[^a-z0-9]+", "_", text).strip("_") or "literature"


def fetch_literature_to_raw(queries="", max_train_mb=MAX_TRAIN_MB, out_root=RAW_DIR):
    """Tải nối tiếp một hoặc nhiều tác giả/chủ đề cho tới khi đạt mức trần max_train_mb."""
    if isinstance(queries, str):
        query_list = [queries.strip()] if queries.strip() else [""]
    else:
        query_list = [q.strip() for q in queries if q and q.strip()] or [""]

    token = os.environ.get("HF_TOKEN")
    max_bytes = (max_train_mb * 1.15) * 1024 * 1024 if max_train_mb > 0 else 0
    total_bytes = 0
    seen_hashes = set()  # Tránh tải trùng cuốn sách nếu khớp nhiều từ khóa

    for query in query_list:
        if max_bytes > 0 and total_bytes >= max_bytes:
            break

        folder_name = slugify(query) if query else "all_books"
        sub_dir = Path(out_root) / folder_name
        sub_dir.mkdir(parents=True, exist_ok=True)

        q_lower = query.lower()
        saved_books = 0
        author_bytes = 0

        print(
            f"Đang tìm tác phẩm cho '{query or 'Tất cả'}' trong '{DEFAULT_LIT_REPO}'..."
        )
        ds = load_dataset(DEFAULT_LIT_REPO, split="train", streaming=True, token=token)

        for row in ds:
            text = (row.get("text") or "").strip()
            if len(text.split()) < 50:
                continue

            if q_lower and q_lower not in text[:600].lower():
                continue

            # Kiểm tra trùng lặp tác phẩm bằng 1000 ký tự đầu
            h = hashlib.md5(text[:1000].encode("utf-8")).hexdigest()
            if h in seen_hashes:
                continue
            seen_hashes.add(h)

            out_file = sub_dir / f"book_{saved_books:04d}.txt"
            out_file.write_text(text, encoding="utf-8")
            b = len(text.encode("utf-8"))
            saved_books += 1
            author_bytes += b
            total_bytes += b

            if max_bytes > 0 and total_bytes >= max_bytes:
                break

        print(
            f"  -> '{query or 'Tất cả'}': lưu {saved_books} tác phẩm "
            f"(~{author_bytes / 1024 / 1024:.2f} MB) | Tổng tích lũy: {total_bytes / 1024 / 1024:.2f} MB"
        )

    if total_bytes == 0:
        raise SystemExit(
            f"Không tìm thấy tác phẩm nào khớp với {query_list} trong {DEFAULT_LIT_REPO}."
        )
