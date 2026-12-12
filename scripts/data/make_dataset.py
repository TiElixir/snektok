import os, sys

folder, out_file = sys.argv[1], sys.argv[2]
files = 0
with open(out_file, "w", encoding="utf-8") as out:
    for root, dirs, names in os.walk(folder):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", ".venv", "venv")]
        for name in names:
            if name.endswith(".py"):
                try:
                    with open(os.path.join(root, name), encoding="utf-8") as f:
                        out.write(f.read() + "\n")
                    files += 1
                except (UnicodeDecodeError, OSError):
                    pass
print(files, "files ->", out_file, f"{os.path.getsize(out_file)/1e6:.1f} MB")