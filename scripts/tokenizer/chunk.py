import re
import json
import heapq
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ROOT / "datasets"
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)

PAT = re.compile(r"""(?: |[^\sA-Za-z_0-9])?[A-Za-z_][A-Za-z_0-9]*| ?\d| ?[^\sA-Za-z_0-9]+|\n[ \t]*(?!\S)|\n|[ \t]+(?!\S)|[ \t]+|\s""")

with (DATASETS / "data.txt").open(encoding="utf-8") as f:
    text = f.read()

train_text = text[:int(0.9 * len(text))]

vocab_size = 10000
min_freq = 1


counter = Counter()
for m in PAT.finditer(train_text):
    b = m.group().encode("utf-8")
    if len(b) > 1:
        counter[b] += 1

words = [list(b) for b in counter]
freqs = list(counter.values())
print("unique chunks:", len(words))

pair_counts = defaultdict(int)
where = defaultdict(set)
for i, w in enumerate(words):
    for p in zip(w, w[1:]):
        pair_counts[p] += freqs[i]
        where[p].add(i)

heap = [(-c, p) for p, c in pair_counts.items()]
heapq.heapify(heap)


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


merges = {}
vocab = {i: bytes([i]) for i in range(256)}
new_id = 256

while new_id < vocab_size and heap:
    neg_count, pair = heapq.heappop(heap)
    count = pair_counts.get(pair, 0)
    if count != -neg_count:
        continue
    if count < min_freq:
        break

    changed = set()
    for i in where.pop(pair, ()):
        w = words[i]
        new_w = merge(w, pair, new_id)
        if len(new_w) == len(w):
            continue
        f = freqs[i]
        for p in zip(w, w[1:]):
            pair_counts[p] -= f
            changed.add(p)
        for p in zip(new_w, new_w[1:]):
            pair_counts[p] += f
            changed.add(p)
            where[p].add(i)
        words[i] = new_w

    pair_counts.pop(pair, None)
    changed.discard(pair)
    for p in changed:
        c = pair_counts[p]
        if c > 0:
            heapq.heappush(heap, (-c, p))
        else:
            pair_counts.pop(p, None)
            where.pop(p, None)

    merges[pair] = new_id
    vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]
    if new_id % 500 == 0:
        print(f"{new_id}: {vocab[new_id].decode('utf-8', errors='replace')!r}  ({count})")
    new_id += 1

with (OUTPUTS / "tokenizer.json").open("w") as f:
    json.dump([[a, b, n] for (a, b), n in merges.items()], f)

with (OUTPUTS / "vocab.txt").open("w", encoding="utf-8") as f:
    for i, tok in vocab.items():
        f.write(f"{i}\t{tok.decode('utf-8', errors='replace')!r}\n")

print("saved", len(merges), "merges to", OUTPUTS / "tokenizer.json")
