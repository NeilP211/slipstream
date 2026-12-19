"""Tokenizer wrapper over a Hugging Face `tokenizer.json`, plus the text side of serving.

EOS ids come from `generation_config.json` (an int or a list), falling back to
`config.json`. The `tokenizers` library applies the file's own post-processor, so
`encode` adds exactly the special tokens the checkpoint's authors configured.

Serving helpers:
- `ChatTemplate`: the checkpoint's Jinja chat template (`chat_template.jinja`, else the
  `chat_template` entry of `tokenizer_config.json`), rendered the way `transformers` renders it:
  sandboxed environment, `trim_blocks` and `lstrip_blocks`, `tojson`, `raise_exception`,
  `strftime_now`, the special token strings and `tools=None` in the context. The rendered text
  is encoded without adding special tokens, since the template writes them itself.
- `IncrementalDetokenizer`: turns a token stream into text deltas. It decodes a short window
  (the previous emitted chunk plus the new tokens) and emits only when the window text grew and
  does not end in U+FFFD, so a character split across byte-level tokens is held back until it is
  complete. `flush` emits whatever is left. The deltas join to `decode(ids)`.
- `StopMatcher`: cuts text at the earliest stop string and holds back any tail that could still
  grow into one, so a stop string is never streamed to the client.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment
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


class ChatTemplateError(ValueError):
    """The chat template is missing, does not compile, or refused the messages."""


def _raise_exception(message: str) -> None:
    raise jinja2.exceptions.TemplateError(message)


def _tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False) -> str:
    # same override as transformers: no HTML escaping
    return json.dumps(
        x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys
    )


_SPECIAL_KEYS = ("bos_token", "eos_token", "unk_token", "pad_token")


class ChatTemplate:
    def __init__(self, source: str, special: dict[str, object]):
        env = ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
        )
        env.filters["tojson"] = _tojson
        env.globals["raise_exception"] = _raise_exception
        env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
        try:
            self._template = env.from_string(source)
        except jinja2.TemplateError as e:
            raise ChatTemplateError(f"chat template does not compile: {e}") from e
        self.special = dict(special)

    @classmethod
    def from_dir(cls, model_dir: str | Path) -> ChatTemplate | None:
        model_dir = Path(model_dir)
        cfg_path = model_dir / "tokenizer_config.json"
        cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        source = None
        if (model_dir / "chat_template.jinja").exists():
            source = (model_dir / "chat_template.jinja").read_text()
        else:
            source = cfg.get("chat_template")
            if isinstance(source, list):  # named templates: use the default one
                named = {t.get("name"): t.get("template") for t in source}
                source = named.get("default")
        if not source:
            return None
        special: dict[str, object] = {}
        for key in _SPECIAL_KEYS:
            v = cfg.get(key)
            if isinstance(v, dict):
                v = v.get("content")
            if isinstance(v, str):
                special[key] = v
        if isinstance(cfg.get("additional_special_tokens"), list):
            special["additional_special_tokens"] = cfg["additional_special_tokens"]
        return cls(source, special)

    def render(self, messages: list[dict], add_generation_prompt: bool = True, **kwargs) -> str:
        ctx = {"tools": None, "documents": None, **self.special, **kwargs}
        ctx["messages"] = messages
        ctx["add_generation_prompt"] = add_generation_prompt
        try:
            return self._template.render(**ctx)
        except jinja2.TemplateError as e:
            raise ChatTemplateError(f"chat template failed: {e}") from e


@dataclass
class Tokenizer:
    hf: _HFTokenizer
    eos_ids: tuple[int, ...]
    chat_template: ChatTemplate | None = None

    @classmethod
    def from_dir(cls, model_dir: str | Path) -> Tokenizer:
        model_dir = Path(model_dir)
        path = model_dir / "tokenizer.json"
        if not path.exists():
            raise FileNotFoundError(path)
        return cls(
            _HFTokenizer.from_file(str(path)), read_eos_ids(model_dir),
            ChatTemplate.from_dir(model_dir),
        )  # fmt: skip

    @property
    def vocab_size(self) -> int:
        return self.hf.get_vocab_size(with_added_tokens=True)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return self.hf.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return self.hf.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def apply_chat_template(
        self, messages: list[dict], add_generation_prompt: bool = True, **kwargs
    ) -> list[int]:
        if self.chat_template is None:
            raise ChatTemplateError("this model has no chat template")
        text = self.chat_template.render(messages, add_generation_prompt, **kwargs)
        return self.encode(text, add_special_tokens=False)


class IncrementalDetokenizer:
    def __init__(self, tok: Tokenizer, skip_special_tokens: bool = True):
        self.tok = tok
        self.skip = skip_special_tokens
        self.ids: list[int] = []
        self.text = ""  # everything emitted so far
        self._prefix = 0  # window start: the previous emitted chunk, kept as decode context
        self._read = 0  # end of what has been emitted

    def _delta(self) -> str:
        prefix = self.tok.decode(self.ids[self._prefix : self._read], self.skip)
        new = self.tok.decode(self.ids[self._prefix :], self.skip)
        return new[len(prefix) :] if len(new) > len(prefix) else ""

    def _advance(self, delta: str) -> str:
        self._prefix, self._read = self._read, len(self.ids)
        self.text += delta
        return delta

    def push(self, token_id: int) -> str:
        """Add one token; return the new text it completes (possibly empty)."""
        self.ids.append(token_id)
        delta = self._delta()
        if not delta or delta.endswith("\ufffd"):
            return ""
        return self._advance(delta)

    def flush(self) -> str:
        """Emit what is still held back (an incomplete character becomes U+FFFD)."""
        return self._advance(self._delta())


class StopMatcher:
    def __init__(self, stops: Iterable[str]):
        self.stops = tuple(s for s in stops if s)
        self.text = ""  # everything emitted so far
        self.stopped = False
        self._held = ""

    def _holdback(self, buf: str) -> int:
        """Length of the longest tail of `buf` that is a proper prefix of some stop string."""
        best = 0
        for s in self.stops:
            for k in range(min(len(s) - 1, len(buf)), best, -1):
                if buf.endswith(s[:k]):
                    best = k
                    break
        return best

    def feed(self, delta: str) -> tuple[str, bool]:
        """Add text; return the part that is safe to emit and whether a stop string was hit."""
        if self.stopped:
            return "", True
        buf = self._held + delta
        hits = [i for s in self.stops if (i := buf.find(s)) >= 0]
        if hits:
            emit, self._held, self.stopped = buf[: min(hits)], "", True
        else:
            keep = self._holdback(buf)
            emit, self._held = buf[: len(buf) - keep], buf[len(buf) - keep :]
        self.text += emit
        return emit, self.stopped

    def flush(self) -> str:
        out, self._held = self._held, ""
        self.text += out
        return out

