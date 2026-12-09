import json
from pathlib import Path

rows = []
for p in sorted(Path("results").glob("*.json")):
    r = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(r, dict):
        continue
    rows.append(
        (
            p.stem,
            r.get("params_M", "?"),
            r.get("ppl_syllable", float("nan")),
            r.get("top1_acc", float("nan")),
            r.get("top3_acc", float("nan")),
        )
    )

w_name = max([len("Mô hình")] + [len(r[0]) for r in rows])
print(f"| {'Mô hình':<{w_name}} | Tham số (M) | ppl/âm tiết | Top-1 | Top-3 |")
print(f"|{'-' * (w_name + 2)}|-------------|-------------|-------|-------|")
for name, par, ppl, t1, t3 in rows:
    print(f"| {name:<{w_name}} | {par!s:>11} | {ppl:11.2f} | {t1:5.3f} | {t3:5.3f} |")
