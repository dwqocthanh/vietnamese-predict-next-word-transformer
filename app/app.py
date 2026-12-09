import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gradio as gr

from src.predict import NextWord

MODEL_PATH = os.environ.get("MODEL_PATH", "models/final")
nw = NextWord(MODEL_PATH)


def goi_y(text):
    if not text or not text.strip():
        return None, "Hãy gõ vài từ tiếng Việt vào ô phía trên."
    top = nw.top_words(text, k=3)
    nhan = {w: p for w, p in top}
    cau = nw.suggest_sentences(text, n=3)
    goc = text.rstrip()
    ds = "\n\n".join(f"{i + 1}. {goc} {c}" for i, c in enumerate(cau))
    return nhan, ds


with gr.Blocks(title="Gợi ý từ tiếp theo (tiếng Việt)") as demo:
    gr.Markdown(
        "# DỰ ĐOÁN TỪ TIẾNG VIỆT TIẾP THEO\n"
        "Mô hình: GPT-2 tiếng Việt, fine-tune trên tập truyện. "
        "Gõ vài từ rồi bấm **Gợi ý**."
    )
    box = gr.Textbox(
        label="Văn bản của cậu", lines=3, placeholder="Ví dụ: Hôm nay trời"
    )
    nut = gr.Button("Gợi ý", variant="primary")
    nhan = gr.Label(num_top_classes=3, label="Top 3 từ tiếp theo")
    cau = gr.Textbox(label="Gợi ý câu", lines=7)
    gr.Examples(
        examples=[
            ["Hôm nay trời"],
            ["Cô bé mỉm"],
            ["Chàng thiếu niên rút kiếm"],
        ],
        inputs=box,
    )
    nut.click(goi_y, inputs=box, outputs=[nhan, cau])

if __name__ == "__main__":
    demo.launch()
