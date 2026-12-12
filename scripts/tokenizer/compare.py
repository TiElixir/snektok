import re
import json
from pathlib import Path
import tiktoken

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"
DATASETS = ROOT / "datasets"

PAT = re.compile(r""" ?[A-Za-z_][A-Za-z_0-9]*| ?\d+| ?[^\sA-Za-z_0-9]+|\n|[ \t]+(?!\S)|[ \t]+|\s""")

with (OUTPUTS / "tokenizer.json").open() as f:
    merges = {(a, b): n for a, b, n in json.load(f)}

vocab = {i: bytes([i]) for i in range(256)}
for (a, b), n in merges.items():
    vocab[n] = vocab[a] + vocab[b]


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
    return tuple(out)


def encode_chunk(ids):
    while len(ids) >= 2:
        pair = min(set(zip(ids, ids[1:])), key=lambda p: merges.get(p, float("inf")))
        if pair not in merges:
            break
        ids = merge(ids, pair, merges[pair])
    return ids


cache = {}


def encode(text):
    out = []
    for chunk in PAT.findall(text):
        if chunk not in cache:
            cache[chunk] = encode_chunk(tuple(chunk.encode("utf-8")))
        out.extend(cache[chunk])
    return out


def decode(ids):
    return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")


with (DATASETS / "test_data.txt").open(encoding="utf-8") as f:
    text = f.read()

test_text = text[int(0.9 * len(text)):]
assert decode(encode(test_text[:10000])) == test_text[:10000], "round trip failed"

gpt2 = tiktoken.get_encoding("gpt2")
gpt4 = tiktoken.get_encoding("cl100k_base")

n_bytes = len(test_text.encode("utf-8"))
results = {
    f"mine ({len(vocab)} vocab)": len(encode(test_text)),
    "gpt2 (50k vocab)": len(gpt2.encode(test_text, disallowed_special=())),
    "gpt4 (100k vocab)": len(gpt4.encode(test_text, disallowed_special=())),
}

print(f"test set: {n_bytes:,} bytes\n")
for name, n_tokens in results.items():
    print(f"{name:20s} {n_tokens:>10,} tokens   {n_bytes / n_tokens:.2f} bytes/token")

line = '        with open("datasets/test_data.txt", encoding="utf-8") as f:'
print("\nmine:", [vocab[i].decode("utf-8", "replace") for i in encode(line)])
print("gpt2:", [gpt2.decode([t]) for t in gpt2.encode(line)])
print("gpt4:", [gpt4.decode([t]) for t in gpt4.encode(line)])
