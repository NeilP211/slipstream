"""Tokenizer wrapper over a Hugging Face `tokenizer.json` (encode and decode only).

EOS ids come from `generation_config.json` (an int or a list), falling back to
`config.json`. The `tokenizers` library applies the file's own post-processor, so
`encode` adds exactly the special tokens the checkpoint's authors configured.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from tokenizers import Tokenizer as _HFTokenizer


def _as_ids(value: object) -> tuple[int, ...]:
    if value is None:
        return ()
    if isinstance(value, bool):
        raise ValueError(f"bad token id: {value!r}")
    if isinstance(value, int):
        return (value,)
    if isinstance(value, list) and all(type(v) is int for v in value):
        return tuple(value)
    raise ValueError(f"bad token id list: {value!r}")


def read_eos_ids(model_dir: Path) -> tuple[int, ...]:
    """EOS ids from generation_config.json, else config.json; order kept, duplicates dropped."""
    for name in ("generation_config.json", "config.json"):
        path = model_dir / name
        if path.exists():
            ids = _as_ids(json.loads(path.read_text()).get("eos_token_id"))
            if ids:
                return tuple(dict.fromkeys(ids))
    raise ValueError(f"no eos_token_id in {model_dir}")


@dataclass
class Tokenizer:
    hf: _HFTokenizer
    eos_ids: tuple[int, ...]

    @classmethod
    def from_dir(cls, model_dir: str | Path) -> Tokenizer:
        model_dir = Path(model_dir)
        path = model_dir / "tokenizer.json"
        if not path.exists():
            raise FileNotFoundError(path)
        return cls(_HFTokenizer.from_file(str(path)), read_eos_ids(model_dir))

    @property
    def vocab_size(self) -> int:
        return self.hf.get_vocab_size(with_added_tokens=True)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return self.hf.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return self.hf.decode(list(ids), skip_special_tokens=skip_special_tokens)
