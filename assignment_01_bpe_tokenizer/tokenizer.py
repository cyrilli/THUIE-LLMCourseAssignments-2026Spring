"""Transformers-compatible BPE tokenizer.

Students should not need to modify this file.

Your work in ``bpe.py`` will be called by this wrapper.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, cast

try:
    from transformers import PreTrainedTokenizer
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "transformers is required for this assignment. "
        "Install with: uv sync --group bonus"
    ) from exc

from .bpe import END_OF_WORD, apply_bpe, decode_ids, encode_text, learn_bpe, pre_tokenize

SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]


class BPETokenizer(PreTrainedTokenizer):
    """A small BPE tokenizer that plugs into the Transformers API."""

    vocab_files_names = {"vocab_file": "vocab.json", "merges_file": "merges.txt"}
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(
        self,
        vocab: Optional[Dict[str, int]] = None,
        merges: Optional[List[Tuple[str, str]]] = None,
        vocab_file: Optional[str] = None,
        merges_file: Optional[str] = None,
        unk_token: str = "<unk>",
        pad_token: str = "<pad>",
        bos_token: str = "<bos>",
        eos_token: str = "<eos>",
        **kwargs,
    ) -> None:
        if vocab is None or merges is None:
            if vocab_file is None or merges_file is None:
                raise ValueError("Provide either vocab/merges or vocab_file/merges_file.")
            vocab, merges = self._load_vocab_and_merges(vocab_file, merges_file)

        self.vocab = dict(vocab)
        self.merges = list(merges)
        self._ensure_special_tokens_exist([pad_token, unk_token, bos_token, eos_token])
        self.id_to_token = {index: token for token, index in self.vocab.items()}
        self.merges_ranks = {pair: rank for rank, pair in enumerate(self.merges)}

        super().__init__(
            unk_token=unk_token,
            pad_token=pad_token,
            bos_token=bos_token,
            eos_token=eos_token,
            **kwargs,
        )

    @classmethod
    def train_from_iterator(
        cls,
        text_iter: Iterable[str],
        vocab_size: int,
        min_frequency: int = 2,
        **kwargs,
    ) -> "BPETokenizer":
        vocab, merges = learn_bpe(text_iter, vocab_size, min_frequency)
        for token in SPECIAL_TOKENS:
            if token not in vocab:
                vocab[token] = len(vocab)
        return cls(vocab=vocab, merges=merges, **kwargs)

    @staticmethod
    def _load_vocab_and_merges(vocab_file: str, merges_file: str) -> Tuple[Dict[str, int], List[Tuple[str, str]]]:
        with Path(vocab_file).open("r", encoding="utf-8") as file:
            vocab = json.load(file)

        merges: List[Tuple[str, str]] = []
        with Path(merges_file).open("r", encoding="utf-8") as file:
            for line in file:
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                left, right = stripped.split()
                merges.append((left, right))

        return vocab, merges

    def _ensure_special_tokens_exist(self, tokens: List[str]) -> None:
        for token in tokens:
            if token not in self.vocab:
                self.vocab[token] = len(self.vocab)

    def _tokenize(self, text: str) -> List[str]:
        pieces: List[str] = []
        for word in pre_tokenize(text):
            pieces.extend(apply_bpe(word, self.merges_ranks))
        return pieces

    def _convert_token_to_id(self, token: str) -> int:
        return self.vocab.get(token, self.vocab[str(self.unk_token)])

    def _convert_id_to_token(self, index: int) -> str:
        return self.id_to_token.get(index, str(self.unk_token))

    def get_vocab(self) -> Dict[str, int]:
        return dict(self.vocab)

    @property
    def vocab_size(self) -> int:  # type: ignore[override]
        return len(self.vocab)

    def build_inputs_with_special_tokens(
        self,
        token_ids_0: List[int],
        token_ids_1: Optional[List[int]] = None,
    ) -> List[int]:
        output: List[int] = []
        bos_token_id = cast(Optional[int], self.bos_token_id)
        eos_token_id = cast(Optional[int], self.eos_token_id)

        if bos_token_id is not None:
            output.append(bos_token_id)
        output.extend(token_ids_0)
        if eos_token_id is not None:
            output.append(eos_token_id)

        if token_ids_1 is None:
            return output

        output.extend(token_ids_1)
        if eos_token_id is not None:
            output.append(eos_token_id)
        return output

    def get_special_tokens_mask(
        self,
        token_ids_0: List[int],
        token_ids_1: Optional[List[int]] = None,
        already_has_special_tokens: bool = False,
    ) -> List[int]:
        if already_has_special_tokens:
            return [1 if token_id in self.all_special_ids else 0 for token_id in token_ids_0]

        mask: List[int] = []
        bos_token_id = cast(Optional[int], self.bos_token_id)
        eos_token_id = cast(Optional[int], self.eos_token_id)

        if bos_token_id is not None:
            mask.append(1)
        mask.extend([0] * len(token_ids_0))
        if eos_token_id is not None:
            mask.append(1)

        if token_ids_1 is None:
            return mask

        mask.extend([0] * len(token_ids_1))
        if eos_token_id is not None:
            mask.append(1)
        return mask

    def create_token_type_ids_from_sequences(
        self,
        token_ids_0: List[int],
        token_ids_1: Optional[List[int]] = None,
    ) -> List[int]:
        return [0] * len(self.build_inputs_with_special_tokens(token_ids_0, token_ids_1))

    def convert_tokens_to_string(self, tokens: List[str]) -> str:
        text = "".join(tokens)
        text = text.replace(END_OF_WORD, " ")
        return text.strip()

    def encode(self, text: str, **kwargs) -> List[int]:  # type: ignore[override]
        add_special_tokens = kwargs.pop("add_special_tokens", False)
        if add_special_tokens:
            return super().encode(text, add_special_tokens=True, **kwargs)
        return encode_text(text, self.merges_ranks, self.vocab, str(self.unk_token))

    def decode(self, token_ids: List[int], **kwargs) -> str:  # type: ignore[override]
        skip_special_tokens = kwargs.pop("skip_special_tokens", True)
        if skip_special_tokens:
            token_ids = [token_id for token_id in token_ids if token_id not in self.all_special_ids]
        return decode_ids(token_ids, self.id_to_token)

    def save_vocabulary(self, save_directory: str, filename_prefix: Optional[str] = None) -> Tuple[str, str]:
        save_path = Path(save_directory)
        save_path.mkdir(parents=True, exist_ok=True)

        vocab_name = f"{filename_prefix}-vocab.json" if filename_prefix else "vocab.json"
        merges_name = f"{filename_prefix}-merges.txt" if filename_prefix else "merges.txt"

        vocab_file = save_path / vocab_name
        merges_file = save_path / merges_name

        with vocab_file.open("w", encoding="utf-8") as file:
            json.dump(self.vocab, file, ensure_ascii=False, indent=2)

        with merges_file.open("w", encoding="utf-8") as file:
            file.write("#version: 0.2\n")
            for left, right in self.merges:
                file.write(f"{left} {right}\n")

        return str(vocab_file), str(merges_file)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str | Path, **kwargs) -> "BPETokenizer":
        path = Path(pretrained_model_name_or_path)
        vocab_file = path / "vocab.json"
        merges_file = path / "merges.txt"

        if not vocab_file.exists() or not merges_file.exists():
            raise FileNotFoundError("Expected vocab.json and merges.txt in the directory.")

        return cls(vocab_file=str(vocab_file), merges_file=str(merges_file), **kwargs)