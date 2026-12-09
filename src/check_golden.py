import json
import sys

from src.predict import NextWord

duong_dan = sys.argv[1] if len(sys.argv) > 1 else "models/final"
vang = json.load(open("tests/golden_top3.json", encoding="utf-8"))
nw = NextWord(duong_dan)

tat_ca_dung = True
for cau, ky_vong in vang.items():
    nhan_duoc = [w for w, _ in nw.top_words(cau)]
    mong_doi = [w for w, _ in ky_vong]
    dung = nhan_duoc == mong_doi
    tat_ca_dung &= dung
    print("ĐÚNG " if dung else "LỆCH ", cau, "->", nhan_duoc)

sys.exit(0 if tat_ca_dung else 1)
