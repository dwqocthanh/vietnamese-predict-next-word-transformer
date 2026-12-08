import argparse
import glob
import html
import json
import os
import random
import re
import unicodedata
from pathlib import Path

DINH_CHU = re.compile(r"([.!?…])([A-Za-zÀ-ỹ])")
KHOANG_TRANG = re.compile(r"[ \t ]+")
BOILERPLATE = re.compile(
    r"(https?://|www\.|vnthuquan|chào mừng các bạn đón đọc|"
    r"dự án sách cho thiết bị di động|thư viện online|"
    r"phát hành:|đánh máy:|lời cuối:)",
    re.IGNORECASE,
)
CHU_TRUNG = re.compile(r"[\u4e00-\u9fff]+")


def clean_line(line):
    if BOILERPLATE.search(line):
        return ""
    line = html.unescape(line)  # &amp; -> &
    line = CHU_TRUNG.sub("", line)  # bỏ chữ Trung Quốc
    line = unicodedata.normalize("NFC", line)  # chuẩn hoá dấu tiếng Việt
    line = DINH_CHU.sub(r"\1 \2", line)
    line = KHOANG_TRANG.sub(" ", line).strip()
    return line


def read_lines(path, min_words=3):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = clean_line(raw)
            if len(line.split()) >= min_words:  # bỏ dòng quá ngắn
                yield line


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--max-train-mb", type=float, default=0, help="0 = không giới hạn")
    args = ap.parse_args()

    pattern = os.path.join(args.raw, "**", "*.txt")
    files = glob.glob(pattern, recursive=True)
    if not files:
        raise SystemExit(f"Không thấy file .txt nào trong {args.raw}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if len(files) < 20:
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

    seen_eval = set()  # các dòng của val/test: train không được chứa
    stats = {}
    limit = args.max_train_mb * 1024 * 1024

    for name in ["test", "val", "train"]:
        lines, seen, nbytes = [], set(), 0
        for line in sources[name]:
            if line in seen or line in seen_eval:
                continue  # bỏ dòng trùng
            seen.add(line)
            lines.append(line)
            nbytes += len(line.encode("utf-8")) + 1
            limit = args.max_train_mb * 1024 * 1024
            if name == "train" and limit and nbytes >= limit:
                break
        if name != "train":
            seen_eval |= seen
        (out / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        stats[name] = {
            "files": len(sources[name]),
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
