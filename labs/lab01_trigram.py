from collections import Counter, defaultdict

cau = ["hôm nay trời đẹp", "hôm nay trời mưa", "hôm qua trời mưa", "hôm qua trời nắng"]

trigram = defaultdict(Counter)  # trigram[(a, b)][c] = số lần c đứng sau a b
for s in cau:
    tu = ["<s>", "<s>"] + s.split()
    for a, b, c in zip(tu, tu[1:], tu[2:]):
        trigram[(a, b)][c] += 1


def top3(tu_truoc):
    key = tuple(tu_truoc.split())
    dem = trigram[key]
    tong = sum(dem.values())
    return [(w, round(n / tong, 2)) for w, n in dem.most_common(3)]


print("top3(nay trời):", top3("nay trời"))  # [('mưa', 0.5), ('đẹp', 0.5)]
print("top3(qua trời):", top3("qua trời"))  # [('mưa', 0.5), ('nắng', 0.5)]
