import unicodedata

from src.data_prep import clean_line, split_contiguous_by_bytes, split_files


def test_tach_chu_dinh_sau_dau_cham():
    assert clean_line("ảm đạm.gió mưa") == "ảm đạm. gió mưa"


def test_chuan_hoa_nfc():
    roi = unicodedata.normalize("NFD", "ế")  # chữ ế ở dạng "rời"
    assert clean_line(roi) == "ế"
    assert unicodedata.is_normalized("NFC", clean_line(roi))


def test_khong_dinh_so_thap_phan():
    assert clean_line("giá 3.5 đồng") == "giá 3.5 đồng"


def test_chia_tap_khong_giao_nhau():
    files = [f"f{i}.txt" for i in range(100)]
    p = split_files(files)
    tat_ca = p["train"] + p["val"] + p["test"]
    assert len(tat_ca) == len(set(tat_ca)) == 100
    assert len(p["test"]) == 5 and len(p["val"]) == 5


def test_chia_mot_file_theo_khoi_lien_tiep(tmp_path):
    mot_file = tmp_path / "truyen_lon.txt"
    dong_mau = [f"Đậy là câu truyện thử nghiệm số {i}." for i in range(100)]
    mot_file.write_text("\n".join(dong_mau), encoding="utf-8")

    parts = split_contiguous_by_bytes([str(mot_file)])
    assert len(parts["test"]) > 0
    assert len(parts["val"]) > 0
    assert len(parts["train"]) > 0

    tat_ca = parts["train"] + parts["val"] + parts["test"]
    assert len(tat_ca) == len(set(tat_ca)) == 100

    assert len(parts["train"]) > len(parts["val"])
    assert len(parts["train"]) > len(parts["test"])
