from pathlib import Path

data_file = Path(__file__).resolve().parents[1] / "datasets" / "data.txt"
with data_file.open(encoding="utf-8") as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)
print("vocab size:", vocab_size)

stoi = {ch: i for i, ch in enumerate(chars)}   # string -> integer
itos = {i: ch for i, ch in enumerate(chars)}   # integer -> string


def encode_bytes(s):
    return list(s.encode("utf-8"))

def decode_bytes(ids):
    return bytes(ids).decode("utf-8")

sample = "def hello(self):\n    return 42"
ids = encode_bytes(sample)
print(ids)
print(decode_bytes(ids))
print("same?", decode_bytes(ids) == sample)
