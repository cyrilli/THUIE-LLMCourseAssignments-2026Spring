"""Student-facing tests for Assignment 1.

Run from the repository root:

    uv run python -m pytest assignment_01_bpe_tokenizer/test_tokenizer.py

These tests are intentionally ordered from small helper functions to the full
tokenizer API. When a test fails, fix the earliest failing function first.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest


_ASSIGNMENT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _ASSIGNMENT_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

assignment_pkg = _ASSIGNMENT_DIR.name
student_bpe = importlib.import_module(f"{assignment_pkg}.bpe")


def _get_tokenizer_class():
    try:
        return importlib.import_module(f"{assignment_pkg}.tokenizer").BPETokenizer
    except ImportError:
        pytest.fail(
            "Could not import tokenizer.py. Make sure the course environment is installed, including transformers. "
            "From the repository root, run: uv sync --dev --python 3.11 && uv sync --group bonus",
            pytrace=False,
        )


def _tiny_training_corpus() -> list[str]:
    return [
        "hug hug hug",
        "pug pug",
        "mug",
        "hug mug",
    ]


def _fail_not_implemented(function_name: str) -> None:
    pytest.fail(
        f"{function_name} is not implemented yet. Read its docstring in bpe.py, complete the TODO, and rerun the tests.",
        pytrace=False,
    )


def _call(function_name: str, fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except NotImplementedError:
        _fail_not_implemented(function_name)


def test_01_pre_tokenize() -> None:
    tokens = _call("pre_tokenize", student_bpe.pre_tokenize, "  hello   world\nfrom   bpe  ")
    assert tokens == ["hello", "world", "from", "bpe"]

    mixed_whitespace = _call("pre_tokenize", student_bpe.pre_tokenize, "hello\tworld\n\nfoo")
    assert mixed_whitespace == ["hello", "world", "foo"]


def test_02_word_to_symbols() -> None:
    symbols = _call("_word_to_symbols", student_bpe._word_to_symbols, "cat")
    assert symbols == ("c", "a", "t", student_bpe.END_OF_WORD)


def test_03_get_pair_counts() -> None:
    words = {
        ("h", "u", "g", student_bpe.END_OF_WORD): 3,
        ("p", "u", "g", student_bpe.END_OF_WORD): 2,
    }
    pair_counts = _call("_get_pair_counts", student_bpe._get_pair_counts, words)

    assert pair_counts[("g", student_bpe.END_OF_WORD)] == 5
    assert pair_counts[("u", "g")] == 5
    assert pair_counts[("h", "u")] == 3
    assert pair_counts[("p", "u")] == 2


def test_04_merge_pair() -> None:
    words = {
        ("h", "u", "g", student_bpe.END_OF_WORD): 3,
        ("p", "u", "g", student_bpe.END_OF_WORD): 2,
    }
    merged = _call("_merge_pair", student_bpe._merge_pair, words, ("g", student_bpe.END_OF_WORD))

    assert merged == {
        ("h", "u", "g</w>"): 3,
        ("p", "u", "g</w>"): 2,
    }

    overlapping = {
        ("a", "a", "a", student_bpe.END_OF_WORD): 1,
        ("a", "a", "a", "a", student_bpe.END_OF_WORD): 1,
    }
    overlapping_merged = _call("_merge_pair", student_bpe._merge_pair, overlapping, ("a", "a"))
    assert overlapping_merged == {
        ("aa", "a", student_bpe.END_OF_WORD): 1,
        ("aa", "aa", student_bpe.END_OF_WORD): 1,
    }

    collision = {
        ("a", "b", student_bpe.END_OF_WORD): 2,
        ("ab", student_bpe.END_OF_WORD): 3,
    }
    collision_merged = _call("_merge_pair", student_bpe._merge_pair, collision, ("a", "b"))
    assert collision_merged == {
        ("ab", student_bpe.END_OF_WORD): 5,
    }, "When two words collapse to the same merged symbol tuple, their frequencies should be added."


def test_05_learn_bpe() -> None:
    vocab, merges = _call("learn_bpe", student_bpe.learn_bpe, ["hug hug hug", "pug pug"], vocab_size=9, min_frequency=2)

    assert merges[:4] == [
        ("g", student_bpe.END_OF_WORD),
        ("u", "g</w>"),
        ("h", "ug</w>"),
        ("p", "ug</w>"),
    ]
    assert vocab == {
        student_bpe.END_OF_WORD: 0,
        "g": 1,
        "g</w>": 2,
        "h": 3,
        "hug</w>": 4,
        "p": 5,
        "pug</w>": 6,
        "u": 7,
        "ug</w>": 8,
    }, "Use a deterministic token-to-id mapping for the final vocabulary, such as lexicographic ordering."

    no_merge_vocab, no_merge_rules = _call(
        "learn_bpe",
        student_bpe.learn_bpe,
        ["cat dog"],
        vocab_size=50,
        min_frequency=2,
    )
    assert no_merge_rules == [], "learn_bpe should stop when no pair reaches min_frequency."
    assert "<unk>" not in no_merge_vocab, "learn_bpe should not add special tokens; tokenizer.py adds them later."

    small_vocab, small_merges = _call(
        "learn_bpe",
        student_bpe.learn_bpe,
        ["a b"],
        vocab_size=2,
        min_frequency=2,
    )
    assert small_merges == [], "If vocab_size is already reached by the initial symbol inventory, no merges should be learned."
    assert small_vocab == {
        student_bpe.END_OF_WORD: 0,
        "a": 1,
        "b": 2,
    }, "Use a deterministic token-to-id mapping, such as lexicographic ordering of the final vocabulary."


def test_06_apply_bpe() -> None:
    merges_ranks = {
        ("g", student_bpe.END_OF_WORD): 0,
        ("u", "g</w>"): 1,
        ("h", "ug</w>"): 2,
    }

    assert _call("apply_bpe", student_bpe.apply_bpe, "hug", merges_ranks) == ["hug</w>"]
    assert _call("apply_bpe", student_bpe.apply_bpe, "pug", merges_ranks) == ["p", "ug</w>"]

    repeated_merges = {
        ("a", "a"): 0,
        ("aa", "aa"): 1,
    }
    assert _call("apply_bpe", student_bpe.apply_bpe, "aaaa", repeated_merges) == ["aaaa", student_bpe.END_OF_WORD]

    rank_sensitive_merges = {
        ("a", "b"): 1,
        ("b", "c"): 0,
    }
    assert _call("apply_bpe", student_bpe.apply_bpe, "abc", rank_sensitive_merges) == ["a", "bc", student_bpe.END_OF_WORD], (
        "During inference, choose the currently available pair with the smallest merge rank, not the leftmost pair and not the most frequent pair."
    )


def test_07_encode_text() -> None:
    vocab = {
        student_bpe.END_OF_WORD: 0,
        "a": 1,
        "<unk>": 2,
    }
    ids = _call("encode_text", student_bpe.encode_text, "a az", {}, vocab, "<unk>")
    assert ids == [1, 0, 1, 2, 0]
    assert _call("encode_text", student_bpe.encode_text, "   ", {}, vocab, "<unk>") == []


def test_08_decode_ids() -> None:
    id_to_token = {
        0: "hug</w>",
        1: "p",
        2: "ug</w>",
    }
    decoded = _call("decode_ids", student_bpe.decode_ids, [0, 1, 2], id_to_token)
    assert decoded == "hug pug"

    decoded_with_unknown = _call("decode_ids", student_bpe.decode_ids, [0, 99], id_to_token)
    assert decoded_with_unknown == "hug <unk>", "Unknown ids should decode to <unk> rather than crashing."
    assert _call("decode_ids", student_bpe.decode_ids, [], id_to_token) == ""


def test_09_tokenizer_round_trip() -> None:
    try:
        BPETokenizer = _get_tokenizer_class()
        tokenizer = BPETokenizer.train_from_iterator(_tiny_training_corpus(), vocab_size=20, min_frequency=2)
        ids = tokenizer.encode("hug pug", add_special_tokens=False)
        assert tokenizer.decode(ids) == "hug pug"
    except NotImplementedError:
        _fail_not_implemented("learn_bpe / apply_bpe / encode_text / decode_ids")


def test_10_tokenizer_model_inputs() -> None:
    try:
        BPETokenizer = _get_tokenizer_class()
        tokenizer = BPETokenizer.train_from_iterator(_tiny_training_corpus(), vocab_size=20, min_frequency=2)
        encoded = tokenizer("hug pug", return_special_tokens_mask=True)
    except NotImplementedError:
        _fail_not_implemented("learn_bpe / apply_bpe / encode_text / decode_ids")

    # On the tiny training corpus, both words collapse to single BPE tokens:
    # "hug pug" -> [BOS, "hug</w>", "pug</w>", EOS].
    assert encoded["input_ids"][0] == tokenizer.bos_token_id
    assert encoded["input_ids"][-1] == tokenizer.eos_token_id
    assert encoded["special_tokens_mask"] == [1, 0, 0, 1]


def test_11_batch_padding() -> None:
    try:
        BPETokenizer = _get_tokenizer_class()
        tokenizer = BPETokenizer.train_from_iterator(_tiny_training_corpus(), vocab_size=20, min_frequency=2)
        batch = tokenizer(["hug", "hug pug"], padding=True, return_attention_mask=True)
    except NotImplementedError:
        _fail_not_implemented("learn_bpe / apply_bpe / encode_text / decode_ids")

    assert len(batch["input_ids"]) == 2
    assert len(batch["input_ids"][0]) == len(batch["input_ids"][1])
    # "hug" becomes one BPE token while "hug pug" becomes two, so the shorter
    # sequence needs exactly one pad token after BOS/EOS are added.
    assert batch["attention_mask"][0].count(0) == 1
    assert batch["input_ids"][0][-1] == tokenizer.pad_token_id


def test_12_save_and_load_round_trip(tmp_path: Path) -> None:
    try:
        BPETokenizer = _get_tokenizer_class()
        tokenizer = BPETokenizer.train_from_iterator(_tiny_training_corpus(), vocab_size=20, min_frequency=2)
        tokenizer.save_pretrained(tmp_path)
        reloaded = BPETokenizer.from_pretrained(tmp_path)
    except NotImplementedError:
        _fail_not_implemented("learn_bpe / apply_bpe / encode_text / decode_ids")

    assert (tmp_path / "vocab.json").exists()
    assert (tmp_path / "merges.txt").exists()
    assert tokenizer.encode("hug mug", add_special_tokens=False) == reloaded.encode("hug mug", add_special_tokens=False)
    assert tokenizer.decode(tokenizer.encode("hug mug", add_special_tokens=False)) == reloaded.decode(reloaded.encode("hug mug", add_special_tokens=False))