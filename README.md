# snektok 🐍

A byte-pair encoding (BPE) tokenizer for source code, written from scratch in plain Python.

The tokenizer itself is language-agnostic: point the trainer at a corpus in any programming language (or a mix of several) and it learns that language's tokens. The results below are for a tokenizer trained and evaluated on Python.

On Python, at a 10k vocabulary it uses **32% fewer tokens than GPT-2's 50k tokenizer** on code it has never seen, and at 100k it comes **within 12% of GPT-4** at the same vocabulary size.

## Results (Python)

Trained on Python and tested on 2 MB of unseen Python from a separate shard of The Stack. Bytes per token measures compression: higher is better.

| Tokenizer | Vocab size | Bytes / token | Tokens on test set | vs GPT-2 |
|---|---:|---:|---:|---:|
| **snektok** | 10,000 | 3.16 | 634,413 | 32% fewer |
| **snektok** | 35,000 | 3.51 | 570,494 | 38% fewer |
| **snektok** | 64,000 | 3.62 | 553,272 | 40% fewer |
| **snektok** | 100,000 | 3.68 | 544,844 | 41% fewer |
| GPT-2 (`gpt2`) | 50,257 | 2.16 | 926,944 | |
| GPT-4 (`cl100k_base`) | 100,256 | 4.17 | 480,333 | |

- At **10k**, snektok uses 32% fewer tokens than GPT-2 with a 5x smaller vocabulary, and reaches 76% of GPT-4's compression.
- At **100k**, the same size as GPT-4, it is within 12% of GPT-4.
- Gains flatten past roughly 35k: going from 35k to 100k adds only 0.17 bytes/token. The remaining gap to GPT-4 likely comes from training data volume and pre-tokenization, not vocabulary size.

<!-- Add chart here: outputs/vocab_curve.png -->

### Example

The same line, tokenized by each:

```python
        with open("test_data.txt", encoding="utf-8") as f:
```

| Tokenizer | Tokens | Split |
|---|---:|---|
| snektok (64k) | 17 | `'       '` `' with'` `' open'` `'("'` `'test_data'` `'.'` `'txt'` `'",'` `' encoding'` `'="'` `'utf'` `'-'` `'8'` `'")'` `' as'` `' f'` `':'` |
| GPT-2 | 25 | `' '` x7 `' with'` `' open'` `'("'` `'test'` `'_'` `'data'` `'.'` `'txt'` ... |
| GPT-4 | 17 | `'       '` `' with'` `' open'` `'("'` `'test'` `'_data'` `'.txt'` ... |

GPT-2 spends 7 tokens on indentation. snektok and GPT-4 spend 1.

## How it works

- **Byte-level BPE.** Training starts from the 256 possible bytes and repeatedly merges the most frequent adjacent pair. Any input, including unseen variable names, emoji or non-English comments, can be encoded and decoded losslessly.
- **Code-aware pre-tokenizer.** Before BPE, a regex splits text into chunks, and merges never cross chunk boundaries. The rules are based on structure shared by most programming languages (identifiers, operators, whitespace, numbers), not on any one language's syntax:
  - identifiers keep their leading space (`' return'`, `' self'`), and one leading symbol may attach (`'.append'`, `'(ids'`)
  - a newline is joined with the indentation that follows it
  - runs of operators stay together (`'=='`, `'->'`, `'("'`)
  - numbers are split into single digits, so the vocabulary isn't spent on values like `1998`
- **Fast trainer.** Pair counts are updated incrementally after each merge, and a heap tracks the most frequent pair, instead of recounting every pair on every merge.

## Training on other languages

The Stack is organised by language, so changing one argument in `scripts/data/get_stack.py` switches the corpus:

```python
load_dataset("bigcode/the-stack-dedup", data_dir="data/c", split="train", streaming=True)
```

Use `data/c`, `data/javascript`, `data/rust` and so on, or stream from several and concatenate them for a multi-language tokenizer. A tokenizer only knows the languages it was trained on: the Python tokenizer below will still encode C losslessly, but it won't have learned tokens like `#include`, `->` or `printf`.

## Data (Python results)

- **Training:** about 196 MB of Python from [The Stack (dedup)](https://huggingface.co/datasets/bigcode/the-stack-dedup), streamed with `datasets`. Files over 100 KB are skipped, and a few popular repos are excluded so they can be used for evaluation.
- **Test:** 2 MB from a different shard of The Stack, with the same filters.

Caveat: the train/test split is by shard position, not by repository, so a small number of test files may come from repositories that also appear in training.

## Project layout

```text
datasets/             Generated training and evaluation corpora (ignored by Git)
demo/                 Small tokenizer experiments
outputs/              Generated tokenizer merges and vocabulary (ignored by Git)
scripts/data/         Dataset creation and inspection scripts
scripts/tokenizer/    Tokenizer training and comparison scripts
```

The project metadata and lockfile are in the repository root. `tokenizer_std.json` is a checked-in reference merge list.

## Workflow

Install dependencies with `uv sync`, then run commands from the repository root:

```powershell
uv run python scripts/data/get_stack.py
uv run python scripts/tokenizer/chunk.py
uv run python scripts/data/get_testdata.py
uv run python scripts/tokenizer/compare.py
```

The dataset scripts write `datasets/data.txt` and `datasets/test_data.txt`. `chunk.py` reads the training corpus and writes `outputs/tokenizer.json` and `outputs/vocab.txt`. These generated files are ignored because they can be recreated and the corpora are large.

`get_stack.py` streams from The Stack, which is gated: accept its terms on Hugging Face and run `uv run huggingface-cli login` first.

To build a corpus from local Python files instead, pass a source directory and output path to `scripts/data/make_dataset.py`, for example:

```powershell
uv run python scripts/data/make_dataset.py . datasets/data.txt
```

## Next steps

- Compare against GPT-4 line by line to find where it still wins
- Train a small GPT with each tokenizer to measure whether fewer tokens means a cheaper or better model
- Train and benchmark tokenizers for other languages, plus one multi-language tokenizer, and measure how much a mixed tokenizer loses compared with a single-language one

## Acknowledgements

Andrej Karpathy's ["Let's build the GPT Tokenizer"](https://www.youtube.com/watch?v=zduSFxRajkE) lecture was the starting point.