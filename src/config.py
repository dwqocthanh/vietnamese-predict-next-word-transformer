RAW_DIR = "data/raw"
PROC_DIR = "data/processed"
SPM_PREFIX = "models/spm_vi8k"
PRETRAINED = "chronopt-research/vietnamese-gpt2-base"

MAX_TRAIN_MB = 70

# Điền tên dataset Hugging Face nếu muốn chạy thẳng dữ liệu chuẩn (vd: "vietgpt/binhvq_news_vi").
HF_DATASET = ""

# Dùng khi HF_DATASET = "" và data/raw/ đang trống.
# Từ khóa lọc tác giả / chủ đề trong kho văn học (vd: "Nguyễn Nhật Ánh", "Nguyễn Hiến Lê", "truyện ngắn", "kiếm hiệp").
# Để rỗng "" nếu muốn lấy ngẫu nhiên từ kho văn học mặc định.
STYLE_QUERY = [
    "Nguyễn Nhật Ánh",
    "Võ Quảng",
    "Đoàn Giỏi",
    "Nguyễn Ngọc Tư",
    "Dương Thụy",
    "Tô Hoài",
    "Sơn Nam",
    "Hồ Biểu Chánh",
    "Duy Khán",
    "Ma Văn Kháng",
    "Thạch Lam",
    "Nam Cao",
    "Vũ Trọng Phụng",
    "Nguyễn Công Hoan",
    "Ngô Tất Tố",
    "Nguyễn Huy Thiệp",
    "Phan Hồn Nhiên",
    "Trang Hạ",
    "Anh Khang",
]
