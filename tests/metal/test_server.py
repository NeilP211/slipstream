"""O11: server conformance. Runs `slipstream serve --model smol135` in a subprocess on a free
localhost port and talks to it with httpx and the `openai` client."""

import json
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from slipstream import fetch
from slipstream.tokenizer import Tokenizer

httpx = pytest.importorskip("httpx")

pytestmark = [pytest.mark.metal, pytest.mark.weights]

MODEL = "smol135"
# Greedy ids for this prompt from tools/make_oracle.py --generate (mlx-lm), see the M2 check
PARIS = "The capital of France is"
PARIS_IDS = [7042, 30, 7042, 314, 260, 3995, 2240, 281]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def tok() -> Tokenizer:
    d = fetch.cache_root() / "models" / MODEL
    if not (d / "model.safetensors").exists():
        pytest.skip(f"{MODEL} not fetched")
    return Tokenizer.from_dir(d)


@pytest.fixture(scope="module")
def base(tok):
    port = _free_port()
    cmd = [sys.executable, "-m", "slipstream.cli", "serve", "--model", MODEL, "--port", str(port),
           "--kv-blocks", "256"]  # fmt: skip
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 120
    try:
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited: {proc.stdout.read()}")
            try:
                if httpx.get(f"{url}/health", timeout=1).status_code == 200:
                    break
            except httpx.TransportError:
                pass
            if time.time() > deadline:
                raise RuntimeError("server did not become healthy in 120 s")
            time.sleep(0.25)
        yield url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


@pytest.fixture(scope="module")
def client(base):
    with httpx.Client(base_url=base, timeout=60) as c:
        yield c


def _metrics(client) -> dict:
    return client.get("/metrics").json()


def _sse(lines) -> tuple[list[dict], bool]:
    """Parse SSE data lines; returns the JSON chunks and whether `data: [DONE]` ended them."""
    chunks, done = [], False
    for line in lines:
        if not line:
            continue
        assert line.startswith("data: "), line
        assert not done, "data after [DONE]"
        data = line[len("data: "):]
        if data == "[DONE]":
            done = True
        else:
            chunks.append(json.loads(data))
    return chunks, done


def _stream(client, path, body) -> tuple[list[dict], bool]:
    with client.stream("POST", path, json={**body, "stream": True}) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        return _sse(list(r.iter_lines()))


def _wait_idle(client, timeout=15.0) -> dict:
    deadline = time.time() + timeout
    while True:
        m = _metrics(client)
        if m["running"] == 0 and m["waiting"] == 0 and m["in_flight"] == 0:
            return m
        if time.time() > deadline:
            raise AssertionError(f"server still busy: {m}")
        time.sleep(0.1)


def test_health_models_metrics(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    models = client.get("/v1/models").json()
    assert models["object"] == "list" and [m["id"] for m in models["data"]] == [MODEL]
    m = _metrics(client)
    assert m["alive"] and m["num_blocks"] == 256 and m["block_size"] == 16
    st = m["step_time"]
    assert st["steps"] == m["steps"]
    assert set(st) >= {"plan_s", "build_s", "eval_s", "commit_s", "host_s", "step_s"}


def test_completion_greedy_matches_oracle(client, tok):
    r = client.post("/v1/completions", json={
        "model": MODEL, "prompt": PARIS, "max_tokens": 8, "temperature": 0,
    })  # fmt: skip
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "text_completion" and body["model"] == MODEL
    (choice,) = body["choices"]
    assert choice["text"] == tok.decode(PARIS_IDS)
    assert choice["finish_reason"] == "length"
    u = body["usage"]
    assert u["prompt_tokens"] == len(tok.encode(PARIS)) == 5
    assert u["completion_tokens"] == 8 and u["total_tokens"] == 13
    assert u["prompt_tokens_details"]["cached_tokens"] == 0
    print(f"O11 completion: {choice['text']!r} usage {u}")


def test_completion_stream_equals_non_stream(client):
    req = {"prompt": "Once upon a time", "max_tokens": 24, "temperature": 0, "ignore_eos": True}
    full = client.post("/v1/completions", json=req).json()
    chunks, done = _stream(client, "/v1/completions",
                           {**req, "stream_options": {"include_usage": True}})  # fmt: skip
    assert done
    assert all(c["object"] == "text_completion" and c["id"] == chunks[0]["id"] for c in chunks)
    text = "".join(c["choices"][0]["text"] for c in chunks if c["choices"])
    assert text == full["choices"][0]["text"]
    reasons = [c["choices"][0]["finish_reason"] for c in chunks if c["choices"]]
    assert reasons[-1] == "length" and set(reasons[:-1]) == {None}
    assert chunks[-1]["choices"] == [] and chunks[-1]["usage"] == full["usage"]
    assert all(c["usage"] is None for c in chunks[:-1])
    # without include_usage no chunk carries a usage field
    chunks, done = _stream(client, "/v1/completions", req)
    assert done and all("usage" not in c for c in chunks)


def test_chat_stream_and_non_stream(client, tok):
    msgs = [{"role": "user", "content": "Name three colors."}]
    req = {"model": MODEL, "messages": msgs, "max_tokens": 20, "temperature": 0}
    full = client.post("/v1/chat/completions", json=req).json()
    assert full["object"] == "chat.completion"
    (choice,) = full["choices"]
    assert choice["message"]["role"] == "assistant"
    assert full["usage"]["prompt_tokens"] == len(tok.apply_chat_template(msgs))
    chunks, done = _stream(client, "/v1/chat/completions",
                           {**req, "stream_options": {"include_usage": True}})  # fmt: skip
    assert done and all(c["object"] == "chat.completion.chunk" for c in chunks)
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
    assert text == choice["message"]["content"]
    assert chunks[-2]["choices"][0]["finish_reason"] == choice["finish_reason"]
    u, fu = chunks[-1]["usage"], full["usage"]
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        assert u[key] == fu[key]
    # the second run of the same chat reuses the full blocks of its prompt
    assert u["prompt_tokens_details"]["cached_tokens"] == 16 * ((fu["prompt_tokens"] - 1) // 16)
    print(f"O11 chat: {text!r} finish {choice['finish_reason']} usage {full['usage']}")


def test_cached_tokens_reported(client):
    prompt = " ".join(f"item{i}" for i in range(60)) + " and then"
    req = {"prompt": prompt, "max_tokens": 4, "temperature": 0}
    first = client.post("/v1/completions", json=req).json()["usage"]
    second = client.post("/v1/completions", json=req).json()["usage"]
    assert first["prompt_tokens"] == second["prompt_tokens"] > 64
    assert first["prompt_tokens_details"]["cached_tokens"] == 0
    cached = second["prompt_tokens_details"]["cached_tokens"]
    assert cached > 0 and cached % 16 == 0 and cached < second["prompt_tokens"]
    print(f"O11 cached tokens: first 0, second {cached} of {second['prompt_tokens']}")


def test_stop_strings(client):
    req = {"prompt": "List the planets of the solar system:", "max_tokens": 32,
           "temperature": 0, "ignore_eos": True}  # fmt: skip
    full = client.post("/v1/completions", json=req).json()["choices"][0]["text"]
    # a stop string that starts in the middle of the greedy output
    words = full.split()
    stop = next(w for w in words[len(words) // 2 :] if len(w) >= 3 and full.index(w) > 0)
    want = full[: full.index(stop)]
    body = client.post("/v1/completions", json={**req, "stop": ["\x00never", stop]}).json()
    assert body["choices"][0]["text"] == want
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["usage"]["completion_tokens"] < 32
    chunks, done = _stream(client, "/v1/completions", {**req, "stop": stop})
    assert done
    text = "".join(c["choices"][0]["text"] for c in chunks)
    assert text == want and stop not in text
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    _wait_idle(client)  # the stop cancelled the request in the engine
    print(f"O11 stop {stop!r}: kept {len(want)} of {len(full)} chars, "
          f"{body['usage']['completion_tokens']} of 32 tokens")  # fmt: skip


def test_stream_disconnect_frees_blocks(base, client):
    before = _wait_idle(client)
    req = {"prompt": "Write a very long story.", "max_tokens": 2000, "temperature": 0,
           "ignore_eos": True, "stream": True}  # fmt: skip
    with httpx.Client(base_url=base, timeout=60) as c:
        with c.stream("POST", "/v1/completions", json=req) as r:
            n = 0
            for line in r.iter_lines():
                n += bool(line)
                if n == 3:
                    break
            assert _metrics(client)["running"] == 1
    after = _wait_idle(client, timeout=10)
    assert after["live_blocks"] == 0
    fin_b, fin_a = before["requests_finished"], after["requests_finished"]
    assert fin_a.get("cancelled", 0) == fin_b.get("cancelled", 0) + 1
    generated = after["tokens_generated"] - before["tokens_generated"]
    assert generated < 2000
    print(f"O11 stream disconnect: cancelled after {generated} tokens, live blocks 0")


def test_non_stream_disconnect_cancels(base, client):
    before = _wait_idle(client)
    host, port = base.removeprefix("http://").split(":")
    body = json.dumps({"prompt": "Count to a million:", "max_tokens": 2000, "temperature": 0,
                       "ignore_eos": True}).encode()  # fmt: skip
    head = (f"POST /v1/completions HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n\r\n").encode()  # fmt: skip
    with socket.create_connection((host, int(port))) as s:
        s.sendall(head + body)
        deadline = time.time() + 10
        while _metrics(client)["running"] == 0:
            assert time.time() < deadline
            time.sleep(0.05)
    after = _wait_idle(client, timeout=10)
    assert after["live_blocks"] == 0
    fin_b, fin_a = before["requests_finished"], after["requests_finished"]
    assert fin_a.get("cancelled", 0) == fin_b.get("cancelled", 0) + 1
    generated = after["tokens_generated"] - before["tokens_generated"]
    assert generated < 2000
    print(f"O11 non-stream disconnect: cancelled after {generated} tokens, live blocks 0")


@pytest.mark.parametrize(
    "path,body,param",
    [
        ("/v1/completions", {"prompt": "x", "n": 2}, "n"),
        ("/v1/completions", {"prompt": "x", "logprobs": 1}, "logprobs"),
        ("/v1/completions", {"prompt": "x", "echo": True}, "echo"),
        ("/v1/completions", {"prompt": ["a", "b"]}, "prompt"),
        ("/v1/completions", {"prompt": "x", "max_tokens": 0}, "max_tokens"),
        ("/v1/completions", {"prompt": [10**9]}, "prompt"),
        ("/v1/completions", {"prompt": "x", "max_tokens": 100000}, None),
        ("/v1/completions", {"prompt": ""}, None),
        ("/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "n": 3}, "n"),
        ("/v1/chat/completions",
         {"messages": [{"role": "user", "content": "x"}], "logprobs": True}, "logprobs"),
        ("/v1/chat/completions",
         {"messages": [{"role": "user", "content": "x"}], "tools": [{"type": "function"}]},
         "tools"),
    ],
)  # fmt: skip
def test_unsupported_and_invalid_are_400(client, path, body, param):
    for stream in (False, True):
        r = client.post(path, json={**body, "stream": stream})
        assert r.status_code == 400, r.text
        err = r.json()["error"]
        assert err["type"] == "invalid_request_error" and err["param"] == param and err["message"]


def test_bad_json_and_wrong_model(client):
    r = client.post("/v1/completions", content=b"{not json")
    assert r.status_code == 400 and "JSON" in r.json()["error"]["message"]
    r = client.post("/v1/completions", json={"model": "gpt-x", "prompt": "x"})
    assert r.status_code == 404


def test_concurrent_requests(client):
    def one(i):
        r = client.post("/v1/completions", json={
            "prompt": f"Story number {i}:", "max_tokens": 16 + i, "temperature": 0.8,
            "seed": i, "ignore_eos": True,
        })  # fmt: skip
        return r.json()

    with ThreadPoolExecutor(6) as ex:
        outs = list(ex.map(one, range(6)))
    for i, o in enumerate(outs):
        assert o["usage"]["completion_tokens"] == 16 + i
        assert o["choices"][0]["finish_reason"] == "length"
    # same seed, same request, run alone twice: same text. (Alone against inside the batch is
    # equal only in fp32; this server runs the bf16 checkpoint, where batch shape moves logits.)
    assert one(3)["choices"][0]["text"] == one(3)["choices"][0]["text"]
    assert _wait_idle(client)["live_blocks"] == 0


def test_openai_client(base):
    openai = pytest.importorskip("openai")
    oc = openai.OpenAI(base_url=f"{base}/v1", api_key="unused", max_retries=0)
    assert [m.id for m in oc.models.list()] == [MODEL]
    c = oc.completions.create(model=MODEL, prompt=PARIS, max_tokens=8, temperature=0)
    assert c.choices[0].finish_reason == "length" and c.usage.completion_tokens == 8
    chat = oc.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": "Say hello."}], max_tokens=12,
        temperature=0,
    )  # fmt: skip
    assert chat.choices[0].message.role == "assistant" and chat.usage.completion_tokens >= 1
    stream = oc.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": "Say hello."}], max_tokens=12,
        temperature=0, stream=True, stream_options={"include_usage": True},
    )  # fmt: skip
    parts, usage = [], None
    for ev in stream:
        if ev.choices:
            parts.append(ev.choices[0].delta.content or "")
        if ev.usage is not None:
            usage = ev.usage
    assert "".join(parts) == chat.choices[0].message.content
    assert usage.completion_tokens == chat.usage.completion_tokens
    with pytest.raises(openai.BadRequestError):
        oc.completions.create(model=MODEL, prompt="x", n=2)
    print(f"O11 openai client: completion {c.choices[0].text!r}, chat "
          f"{chat.choices[0].message.content!r}")  # fmt: skip
