import os

import pytest

from src.predict import NextWord

MODEL = "models/final"
pytestmark = pytest.mark.skipif(
    not os.path.isdir(MODEL), reason="chưa tải mô hình về models/final"
)


def test_top3_hop_le():
    nw = NextWord(MODEL)
    kq = nw.top_words("Hôm nay trời", k=3)
    assert 1 <= len(kq) <= 3
    probs = [p for _, p in kq]
    assert probs == sorted(probs, reverse=True)
    assert all(0 < p <= 1.0 for p in probs)
    assert all(w.strip() == w and w for w, _ in kq)


def test_tu_goi_y_khong_chua_khoang_trang_thua():
    kq = NextWord(MODEL).top_words("Cô bé mỉm")
    assert all(" " not in w for w, _ in kq)


def test_goi_y_cau():
    cau = NextWord(MODEL).suggest_sentences("Hôm nay trời", n=3)
    assert len(cau) == 3
    assert all(isinstance(c, str) and c for c in cau)
