import json
from pathlib import Path

import pytest
from tokenizers import Tokenizer as HFTokenizer
from tokenizers import models, pre_tokenizers

from slipstream import fetch
from slipstream.tokenizer import Tokenizer, read_eos_ids


def _toy_dir(tmp_path: Path, gen: dict | None, cfg: dict | None = None) -> Path:
    vocab = {"<eos>": 0, "<unk>": 1, "the": 2, "cat": 3, "sat": 4}
    hf = HFTokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    hf.pre_tokenizer = pre_tokenizers.Whitespace()
    hf.add_special_tokens(["<eos>"])
    hf.save(str(tmp_path / "tokenizer.json"))
    if gen is not None:
        (tmp_path / "generation_config.json").write_text(json.dumps(gen))
    if cfg is not None:
        (tmp_path / "config.json").write_text(json.dumps(cfg))
    return tmp_path


def test_encode_decode_roundtrip(tmp_path):
    tok = Tokenizer.from_dir(_toy_dir(tmp_path, {"eos_token_id": 0}))
    ids = tok.encode("the cat sat")
    assert ids == [2, 3, 4]
    assert tok.encode("the dog") == [2, 1]
    assert tok.decode(ids) == "the cat sat"
    assert tok.decode([2, 0], skip_special_tokens=True) == "the"
    assert tok.vocab_size == 5
    assert tok.eos_ids == (0,)


def test_eos_list_keeps_order_and_dedups(tmp_path):
    d = _toy_dir(tmp_path, {"eos_token_id": [7, 3, 7]})
    assert read_eos_ids(d) == (7, 3)


def test_eos_falls_back_to_config(tmp_path):
    d = _toy_dir(tmp_path, {"bos_token_id": 1}, {"eos_token_id": 4})
    assert read_eos_ids(d) == (4,)


def test_eos_missing_is_an_error(tmp_path):
    d = _toy_dir(tmp_path, {"bos_token_id": 1})
    with pytest.raises(ValueError, match="no eos_token_id"):
        read_eos_ids(d)


def test_eos_rejects_garbage(tmp_path):
    d = _toy_dir(tmp_path, {"eos_token_id": ["x"]})
    with pytest.raises(ValueError):
        read_eos_ids(d)


def test_missing_tokenizer_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        Tokenizer.from_dir(tmp_path)


def _cached(name: str) -> Path:
    d = fetch.cache_root() / "models" / name
    if not (d / "tokenizer.json").exists():
        pytest.skip(f"{name} not fetched")
    return d


# Expected ids were read from transformers.AutoTokenizer on the pinned snapshots.
@pytest.mark.weights
@pytest.mark.parametrize(
    "name,ids,eos",
    [
        ("smol135", [504, 3575, 282, 4649, 314], (2,)),
        ("qwen3-0.6b", [785, 6722, 315, 9625, 374], (151645, 151643)),
    ],
)
def test_real_tokenizers(name, ids, eos):
    tok = Tokenizer.from_dir(_cached(name))
    assert tok.encode("The capital of France is") == ids
    assert tok.decode(ids) == "The capital of France is"
    assert tok.eos_ids == eos
