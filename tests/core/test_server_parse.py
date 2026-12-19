"""Request parsing and validation of the OpenAI-compatible server (no engine, no MLX)."""

import pytest

from slipstream.server import APIError, parse_request


def _parse(body, chat=False):
    return parse_request(body, chat=chat, model_name="m", default_max_tokens=99)


def _err(body, chat=False) -> APIError:
    with pytest.raises(APIError) as e:
        _parse(body, chat)
    return e.value


def test_completion_defaults():
    gp = _parse({"model": "m", "prompt": "hi"})
    assert (gp.prompt, gp.max_tokens, gp.temperature, gp.top_p, gp.top_k) == ("hi", 16, 1.0, 1.0, 0)
    assert (gp.seed, gp.stop, gp.stream, gp.include_usage, gp.ignore_eos) == (
        None, (), False, False, False,
    )  # fmt: skip
    assert _parse({"prompt": "hi"}).prompt == "hi"  # model may be left out


def test_completion_fields():
    gp = _parse({
        "prompt": [5, 6], "max_tokens": 3, "temperature": 0, "top_p": 0.5, "top_k": -1,
        "seed": 7, "stop": "\n", "stream": True, "stream_options": {"include_usage": True},
        "ignore_eos": True, "n": 1, "logprobs": None, "presence_penalty": 0, "user": "x",
    })  # fmt: skip
    assert gp.prompt == [5, 6] and gp.max_tokens == 3 and gp.temperature == 0.0
    assert gp.top_p == 0.5 and gp.top_k == 0 and gp.seed == 7 and gp.stop == ("\n",)
    assert gp.stream and gp.include_usage and gp.ignore_eos
    assert _parse({"prompt": ["one"]}).prompt == "one"  # a batch of one
    assert _parse({"prompt": "x", "stop": ["a", "b"]}).stop == ("a", "b")


def test_chat_fields():
    msgs = [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
        {"role": "assistant", "content": None},
    ]
    gp = _parse({"messages": msgs, "chat_template_kwargs": {"enable_thinking": False}}, chat=True)
    assert gp.chat and gp.max_tokens == 99
    assert [m["content"] for m in gp.messages] == ["be brief", "a\nb", ""]
    assert gp.template_kwargs == {"enable_thinking": False}
    gp = _parse({"messages": msgs, "max_completion_tokens": 5, "max_tokens": 9}, chat=True)
    assert gp.max_tokens == 5


@pytest.mark.parametrize(
    "extra,param",
    [
        ({"n": 2}, "n"),
        ({"best_of": 3}, "best_of"),
        ({"logprobs": 1}, "logprobs"),
        ({"logprobs": True}, "logprobs"),
        ({"top_logprobs": 2}, "top_logprobs"),
        ({"echo": True}, "echo"),
        ({"suffix": "x"}, "suffix"),
        ({"tools": [{"type": "function"}]}, "tools"),
        ({"tool_choice": "auto"}, "tool_choice"),
        ({"functions": [{"name": "f"}]}, "functions"),
        ({"function_call": "auto"}, "function_call"),
        ({"logit_bias": {"5": 1}}, "logit_bias"),
        ({"presence_penalty": 0.5}, "presence_penalty"),
        ({"frequency_penalty": 1}, "frequency_penalty"),
        ({"repetition_penalty": 1.1}, "repetition_penalty"),
        ({"response_format": {"type": "json_object"}}, "response_format"),
    ],
)
def test_unsupported_parameters_are_400(extra, param):
    e = _err({"prompt": "x", **extra})
    assert e.status == 400 and e.param == param and "not supported" in e.message


@pytest.mark.parametrize(
    "body,param",
    [
        ({"prompt": "x", "max_tokens": 0}, "max_tokens"),
        ({"prompt": "x", "max_tokens": 2.5}, "max_tokens"),
        ({"prompt": "x", "max_tokens": True}, "max_tokens"),
        ({"prompt": "x", "temperature": -0.1}, "temperature"),
        ({"prompt": "x", "temperature": "hot"}, "temperature"),
        ({"prompt": "x", "top_p": 0}, "top_p"),
        ({"prompt": "x", "top_p": 1.5}, "top_p"),
        ({"prompt": "x", "top_k": -2}, "top_k"),
        ({"prompt": "x", "seed": -1}, "seed"),
        ({"prompt": "x", "seed": 2**64}, "seed"),
        ({"prompt": "x", "stop": [1]}, "stop"),
        ({"prompt": "x", "stream": "yes"}, "stream"),
        ({"prompt": "x", "stream_options": []}, "stream_options"),
        ({"prompt": "x", "chat_template_kwargs": 3}, "chat_template_kwargs"),
        ({"max_tokens": 3}, "prompt"),
        ({"prompt": ["a", "b"]}, "prompt"),
        ({"prompt": []}, "prompt"),
        ({"prompt": [1, -1]}, "prompt"),
        ({"prompt": 5}, "prompt"),
    ],
)
def test_bad_values_are_400(body, param):
    e = _err(body)
    assert e.status == 400 and e.param == param


def test_batched_prompt_message():
    assert "batched prompts" in _err({"prompt": ["a", "b"]}).message


@pytest.mark.parametrize(
    "body,param",
    [
        ({}, "messages"),
        ({"messages": []}, "messages"),
        ({"messages": [{"content": "x"}]}, "messages[0]"),
        ({"messages": [{"role": "user", "content": 3}]}, "messages[0].content"),
        ({"messages": [{"role": "user", "content": [{"type": "image_url"}]}]},
         "messages[0].content"),
    ],
)  # fmt: skip
def test_bad_chat_bodies_are_400(body, param):
    e = _err(body, chat=True)
    assert e.status == 400 and e.param == param


def test_wrong_model_is_404_and_body_must_be_object():
    e = _err({"model": "other", "prompt": "x"})
    assert e.status == 404 and e.param == "model"
    assert _err([1, 2]).status == 400
