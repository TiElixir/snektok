import os
from pathlib import Path

data_file = Path(__file__).resolve().parents[2] / "datasets" / "data.txt"
print(os.path.getsize(data_file) / 1e6, "MB")
