import json

from src.predict import NextWord

CAU = ["Hôm nay trời", "Cô bé mỉm", "Tôi đang đi"]
nw = NextWord("models/final")
vang = {s: nw.top_words(s) for s in CAU}
with open("tests/golden_top3.json", "w", encoding="utf-8") as f:
    json.dump(vang, f, ensure_ascii=False, indent=1)
print("Đã lưu tests/golden_top3.json")
