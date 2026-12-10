import argparse
import glob
import html
import json
import os
import random
import re
import unicodedata
from pathlib import Path

from src.config import HF_DATASET, MAX_TRAIN_MB, PROC_DIR, RAW_DIR, STYLE_QUERY
from src.fetch_corpus import fetch_literature_to_raw

DINH_CHU = re.compile(r"([.!?…])([A-Za-zÀ-ỹ])")
KHOANG_TRANG = re.compile(r"[ \t ]+")
BOILERPLATE = re.compile(
    r"(https?://|www\.|vnthuquan|chào mừng các bạn đón đọc|"
    r"dự án sách cho thiết bị di động|thư viện online|"
    r"phát hành:|đánh máy:|lời cuối:)",
    re.IGNORECASE,
)
CHU_TRUNG = re.compile(r"[\u4e00-\u9fff]+")
NGAT_CAU = re.compile(r"(?<=[.!?…])\s+")
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
MAX_SENTENCE_CHARS = 16384


def clean_line(line):
    line = html.unescape(line)
    line = URL_RE.sub(" ", line)
    line = CHU_TRUNG.sub("", line)
    line = unicodedata.normalize("NFC", line)
    line = DINH_CHU.sub(r"\1 \2", line)
    line = KHOANG_TRANG.sub(" ", line).strip()
    return line


def iter_clean_lines(raw, min_words=3):
    """Làm sạch, tách câu và chia nhỏ các đoạn quá dài thành dòng train."""
    line = clean_line(raw)
    if not line:
        return

    # Nếu một dòng quá dài, tách câu.
    parts = (
        NGAT_CAU.split(line) if len(line) > 1000 or BOILERPLATE.search(line) else [line]
    )

    for seg in parts:
        seg = seg.strip()
        if not seg or BOILERPLATE.search(seg):
            continue

        # Chia tiếp đoạn không có dấu kết câu để SentencePiece không bỏ qua.
        if len(seg) > MAX_SENTENCE_CHARS:
            chunks = []
            current = []
            current_chars = 0
            for word in seg.split():
                extra = len(word) + (1 if current else 0)
                if current and current_chars + extra > MAX_SENTENCE_CHARS:
                    chunks.append(" ".join(current))
                    current = [word]
                    current_chars = len(word)
                else:
                    current.append(word)
                    current_chars += extra
            if current:
                chunks.append(" ".join(current))
        else:
            chunks = [seg]

        for chunk in chunks:
            if len(chunk.split()) >= min_words:
                yield chunk


def read_lines(path, min_words=3):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            yield from iter_clean_lines(raw, min_words=min_words)


def split_files(files, seed=42, val_frac=0.05, test_frac=0.05):
    files = sorted(files)
    random.Random(seed).shuffle(files)
    n = len(files)
    n_test = max(1, int(n * test_frac))
    n_val = max(1, int(n * val_frac))
    return {
        "test": files[:n_test],
        "val": files[n_test : n_test + n_val],
        "train": files[n_test + n_val :],
    }


def split_contiguous_by_bytes(files, val_frac=0.05, test_frac=0.05):
    all_lines = []
    total_bytes = 0
    for fp in sorted(files):
        for line in read_lines(fp):
            all_lines.append(line)
            total_bytes += len(line.encode("utf-8")) + 1

    test_cut = int(total_bytes * test_frac)
    val_cut = test_cut + int(total_bytes * val_frac)

    parts = {"test": [], "val": [], "train": []}
    acc = 0
    for line in all_lines:
        b = len(line.encode("utf-8")) + 1
        if acc < test_cut:
            parts["test"].append(line)
        elif acc < val_cut:
            parts["val"].append(line)
        else:
            parts["train"].append(line)
        acc += b
    return parts


def load_hf_stream(repo_id, max_train_mb=MAX_TRAIN_MB, docs_per_group=200, min_words=3):
    from datasets import load_dataset

    target_mb = (max_train_mb * 1.15) if max_train_mb > 0 else 0
    print(
        f"Ưu tiên dùng dataset online: '{repo_id}' (tối đa ~{max_train_mb or 'không giới hạn'} MB)..."
    )
    ds = load_dataset(
        repo_id, split="train", streaming=True, token=os.environ.get("HF_TOKEN")
    )

    max_bytes = target_mb * 1024 * 1024
    total_bytes = 0
    docs = {}
    buf = []
    idx = 0

    for row in ds:
        text = max((v for v in row.values() if isinstance(v, str)), key=len, default="")
        for raw in text.splitlines():
            for line in iter_clean_lines(raw, min_words=min_words):
                buf.append(line)
                total_bytes += len(line.encode("utf-8")) + 1

        if len(buf) >= docs_per_group * 5:
            docs[f"hf_part_{idx:04d}"] = buf
            idx += 1
            buf = []

        if max_bytes > 0 and total_bytes >= max_bytes:
            break

    if buf:
        docs[f"hf_part_{idx:04d}"] = buf
    if not docs:
        raise SystemExit(f"Không đọc được văn bản hợp lệ từ {repo_id}")
    return docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=RAW_DIR)
    ap.add_argument("--hf", default=HF_DATASET)
    ap.add_argument("--style", nargs="*", default=STYLE_QUERY)
    ap.add_argument("--out", default=PROC_DIR)
    ap.add_argument("--max-train-mb", type=float, default=MAX_TRAIN_MB)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for old_file in out.glob("*"):
        if old_file.is_file():
            old_file.unlink()

    hf_repo = (args.hf or "").strip()

    # TH1: Có điền link dataset trong config -> chạy thẳng dataset đó
    if hf_repo:
        hf_docs = load_hf_stream(hf_repo, max_train_mb=args.max_train_mb)
        parts = split_files(list(hf_docs.keys()))
        sources = {
            k: (line for key in parts[k] for line in hf_docs[key])
            for k in ["test", "val", "train"]
        }
        file_counts = {k: len(parts[k]) for k in ["test", "val", "train"]}
        names = {"mode": "hf_direct", "repo": hf_repo, "parts": parts}
    else:
        pattern = os.path.join(args.raw, "**", "*.txt")
        files = glob.glob(pattern, recursive=True)

        # TH3: Không có link dataset VÀ data/raw/ trống -> tự tải có chọn lọc về data/raw/
        if not files:
            fetch_literature_to_raw(
                queries=args.style,
                max_train_mb=args.max_train_mb,
                out_root=args.raw,
            )
            files = glob.glob(pattern, recursive=True)

        # TH2: Đọc từ data/raw/ (có nhiêu lấy bấy nhiêu, tối đa MAX_TRAIN_MB)
        if len(files) >= 3:
            parts = split_files(files)
            sources = {
                k: (line for fp in parts[k] for line in read_lines(fp))
                for k in ["test", "val", "train"]
            }
            file_counts = {k: len(parts[k]) for k in ["test", "val", "train"]}
            names = {k: [os.path.basename(p) for p in v] for k, v in parts.items()}
        else:
            parts_lines = split_contiguous_by_bytes(files)
            sources = parts_lines
            file_counts = {k: len(files) for k in ["test", "val", "train"]}
            names = {
                "mode": "contiguous_bytes",
                "files": [os.path.basename(p) for p in sorted(files)],
            }

    seen_eval = set()
    stats = {}
    limit = args.max_train_mb * 1024 * 1024

    for name in ["test", "val", "train"]:
        lines, seen, nbytes = [], set(), 0
        for line in sources[name]:
            if line in seen or line in seen_eval:
                continue
            seen.add(line)
            lines.append(line)
            nbytes += len(line.encode("utf-8")) + 1
            if name == "train" and limit and nbytes >= limit:
                break
        if name != "train":
            seen_eval |= seen
        (out / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        stats[name] = {
            "files": file_counts[name],
            "lines": len(lines),
            "mb": round(nbytes / 1024 / 1024, 2),
        }

    (out / "split_files.json").write_text(
        json.dumps(names, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (out / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
