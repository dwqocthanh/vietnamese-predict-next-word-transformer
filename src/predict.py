import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.utils import get_device

MAX_CTX = 256  # chỉ giữ tối đa chừng này token cuối của câu nhập


class NextWord:
    def __init__(self, path, device=None):
        self.device = device or get_device()
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path).to(self.device).eval()

    def _encode(self, text):
        ids = self.tok(text.rstrip(), return_tensors="pt").input_ids
        return ids[:, -MAX_CTX:].to(self.device)

    @torch.no_grad()
    def _probs(self, ids):
        logits = self.model(ids).logits[0, -1].float()
        return torch.softmax(logits, dim=-1)

    def _bat_dau_tu_moi(self, token_id):
        return self.tok.decode(
            [token_id], clean_up_tokenization_spaces=False
        ).startswith(" ")

    @torch.no_grad()
    def _hoan_thanh_tu(self, ids, first_id, max_extra=3):
        seq = torch.cat([ids, torch.tensor([[first_id]], device=self.device)], dim=1)
        pieces = [first_id]
        for _ in range(max_extra):
            nxt = int(self._probs(seq).argmax())
            txt = self.tok.decode([nxt], clean_up_tokenization_spaces=False)
            if (
                nxt == self.tok.eos_token_id
                or txt.startswith(" ")
                or (txt and not (txt.isalpha() or txt == " "))
            ):
                break  # sang từ mới / dấu câu / hết
            pieces.append(nxt)
            seq = torch.cat([seq, torch.tensor([[nxt]], device=self.device)], dim=1)
        return self.tok.decode(pieces, clean_up_tokenization_spaces=False).strip()

    @torch.no_grad()
    def top_words(self, text, k=3, pool=60):
        ids = self._encode(text)
        p, idx = self._probs(ids).topk(pool)
        tu_da_co = {t.lower() for t in text.split()}  # lấy các từ đã có trong câu nhập
        ket_qua = {}
        for prob, i in zip(p.tolist(), idx.tolist()):
            if not self._bat_dau_tu_moi(i):
                continue
            w = self._hoan_thanh_tu(ids, i)
            if w and w.lower() not in tu_da_co:  # bỏ qua nếu lặp lại từ trong câu nhập
                ket_qua[w] = ket_qua.get(w, 0.0) + prob
        top = sorted(ket_qua.items(), key=lambda kv: -kv[1])[:k]
        return top

    @torch.no_grad()
    def suggest_sentences(
        self,
        text,
        n=3,
        max_new_tokens=24,
        top_p=0.9,
        temperature=0.8,
        repetition_penalty=1.18,
        no_repeat_ngram_size=3,
    ):
        ids = self._encode(text)
        pad = self.tok.pad_token_id
        if pad is None:
            pad = self.tok.eos_token_id
        out = self.model.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            do_sample=True,
            top_p=top_p,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            max_new_tokens=max_new_tokens,
            num_return_sequences=n,
            pad_token_id=pad,
        )
        cau = []
        for seq in out:
            tiep = self.tok.decode(
                seq[ids.size(1) :],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            m = re.search(r"[.!?…]", tiep)
            if m:
                tiep = tiep[: m.end()]  # cắt ở cuối câu đầu tiên
            cau.append(tiep.strip())
        return cau


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "models/final"
    nw = NextWord(path)

    def du_doan(cau):
        print(f"\n'{cau} ...'")
        for w, p in nw.top_words(cau):
            print(f"  {w:<12} {p * 100:5.1f}%")
        for c in nw.suggest_sentences(cau):
            print("  ->", cau, c)

    if len(sys.argv) > 2:
        for s in sys.argv[2:]:
            du_doan(s)
    else:
        print("\nĐã tải mô hình xong! (Nhấn Enter trống để thoát)")
        while True:
            try:
                cau = input("\nNhập vào 1 câu/chữ bất kỳ: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not cau:
                print("Đã thoát.")
                break
            du_doan(cau)
