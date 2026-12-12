from pathlib import Path

data_file = Path(__file__).resolve().parents[1] / "datasets" / "data.txt"
with data_file.open(encoding="utf-8") as f:
    text = f.read()

small = text[:100_000]
ids = list(small.encode("utf-8"))


def get_stats(ids):
    counts = {}
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def merge(ids, pair, new_id):
    out = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


vocab_size = 400
min_freq = 5

merges = {}
vocab = {i: bytes([i]) for i in range(256)}

for new_id in range(256, vocab_size):
    stats = get_stats(ids)
    pair = max(stats, key=stats.get)
    if stats[pair] < min_freq:
        break
    ids = merge(ids, pair, new_id)
    merges[pair] = new_id
    vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]
    print(f"{new_id}: {vocab[new_id]!r}  ({stats[pair]})")

print("bytes before:", len(small.encode("utf-8")), " tokens after:", len(ids))


def encode(s):
    ids = list(s.encode("utf-8"))
    while len(ids) >= 2:
        stats = get_stats(ids)
        pair = min(stats, key=lambda p: merges.get(p, float("inf")))
        if pair not in merges:
            break
        ids = merge(ids, pair, merges[pair])
    return ids


def decode(ids):
    return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")


for s in ["self", "return self.x", "my_weird_var42", "नमस्ते"]:
    t = encode(s)
    print(repr(s), "->", [vocab[i] for i in t], "| ok:", decode(t) == s)
