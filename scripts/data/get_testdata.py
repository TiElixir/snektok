from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ROOT / "datasets"
DATASETS.mkdir(exist_ok=True)

SHARD = "data/python/data-00050-of-00144.parquet"
TEST_MB = 20
EXCLUDE = ["psf/requests", "pallets/flask", "fastapi/fastapi", "karpathy/nanogpt", "scikit-learn/scikit-learn"]

ds = load_dataset("bigcode/the-stack-dedup", data_files=SHARD, split="train", streaming=True)

written = files = 0
with (DATASETS / "test_data.txt").open("w", encoding="utf-8") as out:
    for row in ds:
        repo = (row.get("max_stars_repo_name") or "").lower()
        if any(name in repo for name in EXCLUDE):
            continue
        code = row["content"]
        if len(code) > 100_000:
            continue
        out.write(code + "\n")
        written += len(code.encode("utf-8"))
        files += 1
        if files % 2000 == 0:
            print(f"{files} files, {written / 1e6:.1f} MB")
        if written > TEST_MB * 1e6:
            break

print(f"done: {files} files, {written / 1e6:.1f} MB -> {DATASETS / 'test_data.txt'}")
