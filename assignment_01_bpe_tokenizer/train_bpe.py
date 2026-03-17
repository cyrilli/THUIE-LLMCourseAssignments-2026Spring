"""Train and save a BPE tokenizer.

Usage:
        # From the repository root:
        uv run python assignment_01_bpe_tokenizer/train_bpe.py \
            --corpus dataset/wikitext2_raw_txt/train.txt \
            --vocab-size 4000 \
            --output assignment_01_bpe_tokenizer/artifacts
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path


_ASSIGNMENT_DIR = Path(__file__).resolve().parent
_ASSIGNMENT_PKG = _ASSIGNMENT_DIR.name

try:
    BPETokenizer = importlib.import_module(f"{_ASSIGNMENT_PKG}.tokenizer").BPETokenizer
except ModuleNotFoundError:
    repo_root = _ASSIGNMENT_DIR.parent
    sys.path.insert(0, str(repo_root))
    BPETokenizer = importlib.import_module(f"{_ASSIGNMENT_PKG}.tokenizer").BPETokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=str, required=True)
    parser.add_argument("--vocab-size", type=int, required=True)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--output", type=str, required=True)
    return parser.parse_args()


def load_corpus(path: str) -> list[str]:
    lines: list[str] = []
    with Path(path).open("r", encoding="utf-8") as file:
        for line in file:
            stripped = line.strip()
            if stripped:
                lines.append(stripped)
    return lines


def estimate_initial_symbol_inventory(corpus_lines: list[str]) -> int:
    symbols = {character for line in corpus_lines for word in line.split() for character in word}
    return len(symbols) + 1


def main() -> None:
    args = parse_args()
    corpus_lines = load_corpus(args.corpus)
    initial_inventory_size = estimate_initial_symbol_inventory(corpus_lines)

    print(f"Loaded {len(corpus_lines)} non-empty lines from {Path(args.corpus).resolve()}")
    print(f"Initial symbol inventory size (characters plus </w>): {initial_inventory_size}")

    if args.vocab_size <= initial_inventory_size:
        print(
            "Warning: vocab_size is not larger than the initial symbol inventory. "
            "This setting will learn zero BPE merges and produce a character-level tokenizer."
        )

    tokenizer = BPETokenizer.train_from_iterator(
        corpus_lines,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
    )
    tokenizer.save_pretrained(args.output)
    print(f"Learned {len(tokenizer.merges)} BPE merges")
    print(f"Saved tokenizer artifacts to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()