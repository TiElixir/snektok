import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
data_dir = root / "datasets"
data_dir.mkdir(exist_ok=True)
data_file = data_dir / "data.txt"

# Python's standard library folder, e.g. C:\Users\you\AppData\Local\Programs\Python\Python312\Lib
stdlib = os.path.dirname(os.__file__)
print("Reading from:", stdlib)

files = 0
with data_file.open("w", encoding="utf-8") as out:
    for root, dirs, names in os.walk(stdlib):
        # skip installed third-party packages and caches (remove "site-packages" to include them)
        dirs[:] = [d for d in dirs if d not in ("site-packages", "__pycache__")]
        for name in names:
            if name.endswith(".py"):
                path = os.path.join(root, name)
                try:
                    with open(path, encoding="utf-8") as f:
                        out.write(f.read() + "\n")
                    files += 1
                except (UnicodeDecodeError, OSError):
                    pass  # skip the odd file that isn't valid UTF-8

print(f"{files} files -> {data_file}, {os.path.getsize(data_file)/1e6:.1f} MB")
