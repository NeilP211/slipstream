"""Incremental detokenizer, stop-string matcher and chat template (tokenizer.py)."""

import json
import random
from pathlib import Path

import pytest
from tokenizers import Tokenizer as HFTokenizer
from tokenizers import decoders, models, pre_tokenizers, trainers

from slipstream import fetch
from slipstream.tokenizer import (
    ChatTemplate,
    ChatTemplateError,
    IncrementalDetokenizer,
    StopMatcher,
    Tokenizer,
)

TEXTS = [
    "The capital of France is Paris.",
    "naive cafe: naïve café, über, señor",
    "你好，世界。東京は日本の首都です。",
    "emoji \U0001f600\U0001f680 and flags \U0001f1eb\U0001f1f7 mixed with text",
    "  leading spaces, tabs\tand\nnew lines\n\n",
    "math: ∑ x² ≤ ∞, arrows → ⇒",
]


@pytest.fixture(scope="module")
def bpe() -> Tokenizer:
    """A small byte-level BPE trained on the texts, so multi-byte characters span tokens."""
    hf = HFTokenizer(models.BPE())
    hf.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    hf.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=300, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["<eos>"],
    )  # fmt: skip
    hf.train_from_iterator(TEXTS * 4, trainer)
    return Tokenizer(hf, (hf.token_to_id("<eos>"),))


def _stream(tok: Tokenizer, ids: list[int], **kw) -> tuple[list[str], str]:
    d = IncrementalDetokenizer(tok, **kw)
    deltas = [d.push(t) for t in ids]
    deltas.append(d.flush())
    return deltas, d.text


def test_byte_level_splits_characters(bpe):
    # the fixture must actually split some character across tokens, or the test proves little
    split = 0
    for text in TEXTS:
        for t in bpe.encode(text):
            if "�" in bpe.decode([t]):
                split += 1
    assert split > 0


def test_deltas_join_to_full_decode(bpe):
    for text in TEXTS:
        ids = bpe.encode(text)
        deltas, joined = _stream(bpe, ids)
        assert "".join(deltas) == joined == bpe.decode(ids) == text
        assert not any("�" in x for x in deltas)


def test_prefixes_never_emit_replacement_chars(bpe):
    for text in TEXTS:
        ids = bpe.encode(text)
        d = IncrementalDetokenizer(bpe)
        out = ""
        for i, t in enumerate(ids):
            out += d.push(t)
            assert "�" not in out
            assert bpe.decode(ids[: i + 1]).startswith(out)


def test_random_ids_join_after_flush(bpe):
    rnd = random.Random(0)
    v = bpe.vocab_size
    for _ in range(300):
        ids = [rnd.randrange(v) for _ in range(rnd.randrange(1, 20))]
        deltas, joined = _stream(bpe, ids, skip_special_tokens=False)
        assert joined == bpe.decode(ids)


def test_skip_special_tokens(bpe):
    eos = bpe.eos_ids[0]
    ids = bpe.encode("Paris.") + [eos]
    assert _stream(bpe, ids)[1] == "Paris."
    assert _stream(bpe, ids, skip_special_tokens=False)[1] == "Paris.<eos>"


# stop strings


def _feed(m: StopMatcher, deltas: list[str]) -> tuple[str, bool]:
    out = ""
    for x in deltas:
        emit, stopped = m.feed(x)
        out += emit
        if stopped:
            return out, True
    return out + m.flush(), False


def test_stop_inside_one_delta():
    assert _feed(StopMatcher(["\n\n"]), ["Hello", " world\n\nmore"]) == ("Hello world", True)


def test_stop_spanning_deltas_and_held_back_text():
    m = StopMatcher(["END"])
    assert m.feed("abc E") == ("abc ", False)  # "E" may start the stop string
    assert m.feed("N") == ("", False)
    assert m.feed("Dx") == ("", True)
    assert m.text == "abc "


def test_partial_match_released_when_it_is_not_a_stop():
    m = StopMatcher(["END"])
    assert m.feed("abc EN") == ("abc ", False)
    assert m.feed("o") == ("ENo", False)
    assert m.flush() == ""


def test_earliest_stop_wins_and_flush_returns_held_text():
    assert _feed(StopMatcher(["cd", "b"]), ["abcd"]) == ("a", True)
    assert _feed(StopMatcher(["xyz"]), ["ab", "cx", "y"]) == ("abcxy", False)
    assert _feed(StopMatcher([]), ["a", "b"]) == ("ab", False)
    assert _feed(StopMatcher(["", "q"]), ["aq"]) == ("a", True)


def test_stop_at_start():
    assert _feed(StopMatcher(["<"]), ["<tag>"]) == ("", True)


# chat template

TOY = (
    "{% for m in messages %}<{{ m['role'] }}>{{ m['content'] }}{{ eos_token }}\n{% endfor %}"
    "{% if add_generation_prompt %}<assistant>{% endif %}"
    "{% if flag is defined %}[{{ flag }}]{% endif %}"
)


def test_toy_template():
    ct = ChatTemplate(TOY, {"eos_token": "</s>"})
    msgs = [{"role": "user", "content": "hi"}]
    assert ct.render(msgs) == "<user>hi</s>\n<assistant>"
    assert ct.render(msgs, add_generation_prompt=False) == "<user>hi</s>\n"
    assert ct.render(msgs, flag="x").endswith("[x]")


def test_template_errors_are_chat_template_errors():
    ct = ChatTemplate("{{ raise_exception('no system role') }}", {})
    with pytest.raises(ChatTemplateError, match="no system role"):
        ct.render([])
    with pytest.raises(ChatTemplateError):
        ChatTemplate("{% for %}", {})


def test_template_is_sandboxed():
    ct = ChatTemplate("{{ messages.__class__.__mro__ }}", {})
    with pytest.raises(ChatTemplateError):
        ct.render([])


def test_template_from_dir(tmp_path):
    vocab = {"<unk>": 0, "a": 1}
    hf = HFTokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    hf.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": 0}))
    assert Tokenizer.from_dir(tmp_path).chat_template is None
    cfg = {"chat_template": TOY, "eos_token": {"content": "</s>"}}
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(cfg))
    tok = Tokenizer.from_dir(tmp_path)
    msgs = [{"role": "user", "content": "a"}]
    assert tok.chat_template.render(msgs) == "<user>a</s>\n<assistant>"
    (tmp_path / "chat_template.jinja").write_text("{{ 'file wins' }}")
    assert Tokenizer.from_dir(tmp_path).chat_template.render([]) == "file wins"


def _cached(name: str) -> Path:
    d = fetch.cache_root() / "models" / name
    if not (d / "tokenizer.json").exists():
        pytest.skip(f"{name} not fetched")
    return d


CHATS = [
    [{"role": "user", "content": "What is the capital of France?"}],
    [
        {"role": "system", "content": "You answer in one word."},
        {"role": "user", "content": "Capital of France?"},
        {"role": "assistant", "content": "Paris"},
        {"role": "user", "content": "And of Japan? 東京?"},
    ],
]


@pytest.mark.weights
@pytest.mark.parametrize(
    "name,kwargs",
    [("smol135", {}), ("qwen3-0.6b", {}), ("qwen3-0.6b", {"enable_thinking": False})],
)
def test_real_templates_match_transformers(name, kwargs):
    transformers = pytest.importorskip("transformers")
    d = _cached(name)
    ref = transformers.AutoTokenizer.from_pretrained(str(d))
    tok = Tokenizer.from_dir(d)
    for msgs in CHATS:
        kw = {"add_generation_prompt": True, **kwargs}
        want = ref.apply_chat_template(msgs, tokenize=False, **kw)
        assert tok.chat_template.render(msgs, **kwargs) == want
        want_ids = ref.apply_chat_template(msgs, tokenize=True, **kw)
        if isinstance(want_ids, dict) or hasattr(want_ids, "input_ids"):
            want_ids = want_ids["input_ids"]
        assert tok.apply_chat_template(msgs, **kwargs) == list(want_ids)


@pytest.mark.weights
@pytest.mark.parametrize("name", ["smol135", "qwen3-0.6b"])
def test_real_tokenizers_stream(name):
    tok = Tokenizer.from_dir(_cached(name))
    rnd = random.Random(1)
    for text in TEXTS:
        ids = tok.encode(text, add_special_tokens=False)
        for cut in {len(ids), max(1, len(ids) // 2), rnd.randrange(1, len(ids) + 1)}:
            deltas, joined = _stream(tok, ids[:cut])
            assert joined == tok.decode(ids[:cut], skip_special_tokens=True)
    v = tok.vocab_size
    for _ in range(100):
        ids = [rnd.randrange(v) for _ in range(rnd.randrange(1, 12))]
        assert _stream(tok, ids, skip_special_tokens=False)[1] == tok.decode(ids)
