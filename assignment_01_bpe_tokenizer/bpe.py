"""Student scaffold for a simple Byte Pair Encoding tokenizer.

You only need to edit this file.

The provided ``tokenizer.py`` wrapper will call these functions to train,
encode, decode, save, and reload your tokenizer.

Recommended implementation order:

1. ``pre_tokenize``
2. ``_word_to_symbols``
3. ``_get_pair_counts``
4. ``_merge_pair``
5. ``learn_bpe``
6. ``apply_bpe``
7. ``encode_text``
8. ``decode_ids``

Read the docstring of each function carefully before writing code. The tests are
designed to follow the same order, so if an early function is wrong, later
functions will usually fail as well.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple

END_OF_WORD = "</w>"


def pre_tokenize(text: str) -> List[str]:
    """Split raw text into word-level tokens.

    For this assignment, a simple whitespace-based pre-tokenizer is enough.
    That means runs of spaces and newlines can all be treated as separators.

    Example:
        >>> pre_tokenize("  hello   world\nfrom  bpe  ")
        ["hello", "world", "from", "bpe"]

    What to implement:
    - remove leading and trailing whitespace,
    - split the remaining text into words,
    - return the words as a list of strings.
    """
    raise NotImplementedError("TODO: implement pre_tokenize")


def _word_to_symbols(word: str) -> Tuple[str, ...]:
    """Convert one word into a tuple of symbols ending with ``END_OF_WORD``.

    In the beginning of BPE training, each character is its own symbol. We add
    one extra marker at the end so the tokenizer can tell where a word stops.

    Example:
        >>> _word_to_symbols("cat")
        ("c", "a", "t", "</w>")

    What to implement:
    - break the word into characters,
    - append ``END_OF_WORD`` as the final symbol,
    - return the result as a tuple.
    """
    raise NotImplementedError("TODO: implement _word_to_symbols")


def _get_pair_counts(words: Dict[Tuple[str, ...], int]) -> Counter[Tuple[str, str]]:
    """Count how often each adjacent symbol pair appears.

    The input dictionary represents the current BPE vocabulary at the word
    level:

    - key: a tuple of symbols, such as ``("h", "u", "g", "</w>")``
    - value: how many times that word occurs in the corpus

    You should count every adjacent pair, weighted by the word frequency.

    Example:
        if words = {
            ("h", "u", "g", "</w>"): 3,
            ("p", "u", "g", "</w>"): 2,
        }

        then:
        - ("u", "g") appears 5 times,
        - ("g", "</w>") appears 5 times,
        - ("h", "u") appears 3 times,
        - ("p", "u") appears 2 times.

    What to implement:
    - loop over every word and its frequency,
    - inspect all adjacent pairs inside that word,
    - add the word frequency to the count of each pair,
    - return a ``Counter`` mapping pair -> total count.
    """
    raise NotImplementedError("TODO: implement _get_pair_counts")


def _merge_pair(
    words: Dict[Tuple[str, ...], int],
    pair: Tuple[str, str],
) -> Dict[Tuple[str, ...], int]:
    """Merge one chosen pair everywhere it appears.

    Suppose the best pair is ``("l", "l")``. Then every occurrence of
    ``"l", "l"`` inside a word should become the merged symbol ``"ll"``.

    Example:
        input word: ("h", "e", "l", "l", "o", "</w>")
        merge pair: ("l", "l")
        output word: ("h", "e", "ll", "o", "</w>")

    Important detail:
    - walk left to right,
    - when you merge a pair, skip both symbols that formed it,
    - otherwise copy the current symbol unchanged.

    What to implement:
    - build a new dictionary with the same frequencies,
    - replace each matching adjacent pair with the concatenated symbol,
    - if two different input words become the same tuple after merging, add
      their frequencies together in the output dictionary,
    - return the new dictionary.
    """
    raise NotImplementedError("TODO: implement _merge_pair")


def learn_bpe(
    corpus_iter: Iterable[str],
    vocab_size: int,
    min_frequency: int = 2,
) -> Tuple[Dict[str, int], List[Tuple[str, str]]]:
    """Learn BPE merges from a text corpus.

    This is the training loop of the assignment.

    High-level algorithm:
    1. Count how often each word appears in the corpus.
    2. Convert each word into a tuple of symbols ending in ``END_OF_WORD``.
     3. Build the initial vocabulary from all symbols that appear across the
         word tuples from step 2. This includes individual characters and
         ``END_OF_WORD``.
    4. Repeatedly:
       - count adjacent symbol pairs,
       - find the most frequent pair,
       - stop if there are no pairs left,
       - stop if the best pair frequency is below ``min_frequency``,
       - merge that pair in every word,
       - add the merged symbol to the vocabulary,
       - append the pair to the ``merges`` list.
    5. Convert the final vocabulary into a token-to-id dictionary.

    Important convention:
    - ``vocab_size`` refers only to the BPE vocabulary learned here.
    - Do not add special tokens such as ``<unk>`` or ``<pad>`` in this
      function. The wrapper in ``tokenizer.py`` will add them later.
    - If the initial symbol vocabulary already has size greater than or equal
      to ``vocab_size``, do not perform any merges. Just return the current
            vocabulary and an empty merge list.
        - In that case, the returned vocabulary may be larger than ``vocab_size``.
            Do not trim tokens away from the initial symbol inventory.

    Vocabulary ids:
    - Build the final token-to-id mapping deterministically.
    - A simple choice is to sort the final vocabulary lexicographically and
      then assign ids in that sorted order.

    Determinism requirement:
    - If multiple pairs have the same highest count, break ties
      lexicographically. One simple way is to choose the pair that is minimal
      under the key ``(-count, pair)``.

    Returns:
    - ``vocab_map``: a dictionary mapping token string -> integer id
    - ``merges``: a list of pairs in the exact order they were learned
    """
    raise NotImplementedError("TODO: implement learn_bpe")


def apply_bpe(word: str, merges: Dict[Tuple[str, str], int]) -> List[str]:
    """Apply learned BPE merges to one word.

    Input:
    - ``word`` is a plain string such as ``"hug"``
    - ``merges`` maps a pair to its rank, where a smaller rank means the pair
      was learned earlier and should be applied first

    Example:
        merges = {
            ("g", "</w>"): 0,
            ("u", "g</w>"): 1,
            ("h", "ug</w>"): 2,
        }

        apply_bpe("hug", merges) should return ["hug</w>"]

    High-level algorithm:
    1. Start from ``list(word) + [END_OF_WORD]``.
    2. List all adjacent pairs that currently exist.
    3. Among the pairs that appear in ``merges``, choose the one with the
       smallest rank.
    4. Merge that pair everywhere it appears in the current symbol sequence.
    5. Repeat until no available pair can be merged anymore.

        Important note:
        - This is different from training. During inference, select the currently
            available pair with the smallest learned merge rank, not the most
            frequent pair.

    Return:
    - the final list of BPE pieces for this word.
    """
    raise NotImplementedError("TODO: implement apply_bpe")


def encode_text(
    text: str,
    merges: Dict[Tuple[str, str], int],
    vocab: Dict[str, int],
    unk_token: str,
) -> List[int]:
    """Encode text into token ids.

    What to do:
    1. Pre-tokenize the input text into words.
    2. Run ``apply_bpe`` on each word.
    3. Convert each resulting piece into its integer id using ``vocab``.
    4. If a piece is missing from the vocabulary, use the id of ``unk_token``.

    Example:
        if the text is ``"hug pug"`` and BPE splits it into
        ``["hug</w>", "p", "ug</w>"]``, then you should return the matching ids.
    """
    raise NotImplementedError("TODO: implement encode_text")


def decode_ids(ids: Sequence[int], id_to_token: Dict[int, str]) -> str:
    """Decode token ids back into text.

    What to do:
    1. Map each id back to a token string.
    2. Join all token strings together.
    3. Replace every occurrence of ``END_OF_WORD`` with a space.
    4. Strip the final result so there is no extra space at the beginning or end.

    Example:
        if the token strings are ``["hug</w>", "p", "ug</w>"]``,
        the decoded result should be ``"hug pug"``.

    For unknown ids, it is fine to fall back to the string ``"<unk>"``.
    """
    raise NotImplementedError("TODO: implement decode_ids")