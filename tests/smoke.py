"""Run the real CLI and loopback server with one local Qwen checkpoint."""

import argparse
import base64
import contextlib
import hashlib
import http.client
import json
import re
import selectors
import socket
import struct
import subprocess
import tempfile
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUESTION = "What is the capital of Brazil?"
CAP = 16
SCHEMA = {
    "type": "object",
    "properties": {
        "city": {"type": "string", "maxLength": 20},
        "people": {"type": "integer", "minimum": 1000, "maximum": 99999999},
        "coast": {"type": "boolean"},
        "near": {
            "type": "array",
            "items": {"enum": ["beach", "river", "hill"]},
            "maxItems": 2,
        },
    },
    "required": ["city", "people", "coast", "near"],
    "additionalProperties": False,
}
TOOL = {
    "type": "function",
    "function": {
        "name": "look_up_place",
        "description": "Look up a place",
        "parameters": SCHEMA,
    },
}
COLORS = {"red": b"\xff\0\0", "green": b"\0\xc8\0", "blue": b"\0\0\xff"}
# Why there are no pictures with some models and Macs. No other reason counts.
BLIND = (
    "this model reads only texts",
    "for pictures, this model needs the file",
    "pictures need --metal",
    "pictures need Metal 4",
)
# The newer of the two places to ask for a reply.
NEWER = "/v1/responses"
COLOR_QUESTION = "What color is this picture? Reply with one word."


def check_place(text, call=False):
    place = json.loads(text)
    names, wanted = list(place), SCHEMA["required"]
    # The parameters of a call can come in any order.
    assert sorted(names) == sorted(wanted) if call else names == wanted, text
    assert isinstance(place["city"], str) and len(place["city"]) <= 20, text
    assert type(place["people"]) is int and 1000 <= place["people"] <= 99999999, text
    assert type(place["coast"]) is bool, text
    near = place["near"]
    assert isinstance(near, list) and len(near) <= 2, text
    assert {*near} <= {"beach", "river", "hill"}, text


def png(width, height, pixels):
    """A picture as a file. Three bytes per pixel, row by row."""

    def chunk(kind, data):
        head = struct.pack(">I", len(data)) + kind + data
        return head + struct.pack(">I", zlib.crc32(kind + data))

    row = 3 * width
    lines = b"".join(b"\0" + pixels[row * y : row * (y + 1)] for y in range(height))
    size = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    parts = (
        chunk(b"IHDR", size),
        chunk(b"IDAT", zlib.compress(lines)),
        chunk(b"IEND", b""),
    )
    return b"\x89PNG\r\n\x1a\n" + b"".join(parts)


def colors_in(text):
    return [name for name in COLORS if name in text.lower()]


def show(file):
    url = "data:image/png;base64," + base64.b64encode(file).decode()
    return {"type": "image_url", "image_url": {"url": url}}


def cli(exe, *args, text=None, error=False):
    p = subprocess.run(
        [*exe, *args],
        input=text,
        text=True,
        capture_output=True,
        check=False,
        timeout=60,
    )
    if error:
        assert p.returncode == 1 and "blood-runner:" in p.stderr, (
            args,
            p.returncode,
            p.stderr,
        )
        return p.stderr
    p.check_returncode()
    return p.stdout


def next_line(log):
    with selectors.DefaultSelector() as selector:
        selector.register(log, selectors.EVENT_READ)
        assert selector.select(60), "the server says nothing"
        return log.readline().decode()


@contextlib.contextmanager
def server(exe, *args, size=1024):
    """Start a server, and give its port and what it writes to stderr."""
    process = subprocess.Popen(
        [*exe, "--serve", "0", "--ctx", str(size), *args],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        # Lines that wait in a buffer would be invisible to select.
        bufsize=0,
    )
    try:
        place = r"Blood Runner listening on http://127\.0\.0\.1:(\d+)/v1\n"
        # With --stats, some lines about the model come first.
        while not (match := re.fullmatch(place, line := next_line(process.stderr))):
            failed = not line or line.startswith("blood-runner:")
            assert not failed, f"server failed to start: {line}"
        yield int(match[1]), process.stderr
        assert process.poll() is None, "server exited unexpectedly"
    finally:
        process.terminate()
        try:
            process.wait(5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        process.stderr.close()


def connect(port, data=None, path="/v1/chat/completions", headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    payload = (
        data if isinstance(data, (bytes, type(None))) else json.dumps(data).encode()
    )
    conn.request(
        "GET" if data is None else "POST",
        path,
        payload,
        {"Content-Type": "application/json", **(headers or {})},
    )
    return conn


def request(port, data=None, *, path="/v1/chat/completions", status=200, headers=None):
    with contextlib.closing(connect(port, data, path, headers)) as conn:
        response = conn.getresponse()
        body = response.read()
        assert response.status == status, (response.status, body[:250])
        if response.headers.get_content_type() == "text/event-stream":
            frames = body.decode().split("\n\n")
            assert frames[-2:] == ["data: [DONE]", ""]
            assert all(f.startswith("data: ") for f in frames[:-1])
            return [json.loads(f[6:]) for f in frames[:-2]]
        obj = json.loads(body)
        if status != 200:
            assert obj["error"]["message"]
        return obj


def streamed(frames, field="content"):
    """The text of a streamed reply, and why it ended."""
    choices = [c for f in frames for c in f["choices"]]
    text = "".join(c["delta"].get(field, "") for c in choices)
    return text, choices[-1]["finish_reason"]


def check_api(port, chat):
    assert request(port, path="/health") == {"status": "ok"}
    model = request(port, path="/v1/models")["data"][0]["id"]
    assert model == "blood-runner"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": QUESTION}],
        "max_tokens": CAP,
    }
    result = request(port, payload)
    choice = result["choices"][0]
    assert choice["message"] == {"role": "assistant", "content": chat[0]["text"]}
    assert choice["finish_reason"] == chat[0]["finish_reason"]
    assert result["usage"]["prompt_tokens"] == len(chat[0]["input_ids"])
    assert result["usage"]["completion_tokens"] == len(chat[0]["output_ids"]) + int(
        chat[0]["stop_id"] is not None
    )
    stream = dict(payload, stream=True, stream_options={"include_usage": True})
    frames = request(port, stream)
    assert len({f["id"] for f in frames}) == 1
    # The same request again goes on from what the first one left.
    first, again = result["usage"], frames[-1]["usage"]
    assert first.pop("prompt_tokens_details") == {"cached_tokens": 0}
    known = again.pop("prompt_tokens_details")["cached_tokens"]
    assert first == again and 0 < known < again["prompt_tokens"]
    assert frames[0]["choices"][0]["delta"]["role"] == "assistant"
    assert streamed(frames) == (chat[0]["text"], chat[0]["finish_reason"])
    # A second request supplies its own history. A subsequent fresh request
    # must reproduce the first reply without state from that longer history.
    history = [
        *payload["messages"],
        choice["message"],
        {"role": "user", "content": "Repeat it."},
    ]
    answer = request(port, dict(payload, messages=history))
    assert answer["choices"][0]["message"]["content"] == chat[1]["text"]
    assert answer["usage"]["prompt_tokens"] == chat[1]["cached_tokens"] + len(
        chat[1]["input_ids"]
    )
    assert answer["usage"]["prompt_tokens_details"]["cached_tokens"] > 0
    assert request(port, payload)["choices"] == result["choices"]
    fresh = request(port, dict(payload, cache_prompt=False))
    assert fresh["choices"] == result["choices"]
    assert fresh["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    print(
        "Passed model listing, complete JSON, live SSE, usage, history and session isolation"
    )
    for invalid in (
        b"{",
        b"{}{}",
        [],
        {},
        dict(payload, model="other"),
        dict(payload, tools=[{"type": "function"}]),
        dict(payload, messages=[{"role": "user", "content": 5}]),
        dict(payload, messages=[{"role": "user", "content": [{"type": "image_url"}]}]),
        dict(payload, n=2),
        dict(payload, temperature=-0.1),
        dict(payload, top_p=1.1),
        dict(payload, max_tokens=0),
        dict(payload, max_completion_tokens=4),
        dict(payload, chat_template_kwargs={"enable_thinking": "yes"}),
        dict(payload, reasoning_effort=2),
        dict(payload, response_format={"type": "grammar"}),
        dict(payload, response_format=json_format({"type": "text"})),
        dict(payload, response_format=json_format({"minimum": "3"})),
        dict(payload, response_format=json_format({"not": {"type": "null"}})),
    ):
        request(port, invalid, status=400)
    # Apps look for the code or for these words, and then shorten the conversation.
    long = dict(payload, messages=[{"role": "user", "content": " x" * 9000}])
    for body in (long, long | {"stream": True}):
        refused = request(port, body, status=400)["error"]
        assert refused["code"] == "context_length_exceeded"
        words = r"maximum context length is \d+ tokens.* resulted in 90\d\d tokens.*prompt is too long"
        assert re.search(words, refused["message"]), refused["message"]
    request(port, path="/unknown", status=404)
    request(port, payload, status=415, headers={"Content-Type": "text/plain"})
    request(port, payload, status=403, headers={"Host": "example.invalid"})
    # A tunnel can have another port at its other end.
    models = request(port, path="/v1/models", headers={"Host": "localhost:1"})
    assert models["data"][0]["limit"]["context"] > 0
    with (
        contextlib.closing(connect(port, stream)) as conn,
        conn.getresponse() as response,
    ):
        assert response.readline().startswith(b"data: ")
        # Drop the client before the first content event.
    assert request(port, payload)["choices"] == result["choices"]
    # The forms in which other clients send the same request.
    parts = [{"type": "text", "text": QUESTION}]
    other = dict(
        payload,
        messages=[{"role": "user", "content": parts}],
        tools=[],
        logprobs=False,
        store=True,
        top_k=-1,
        seed=-1,
        reasoning_effort="none",
    )
    assert request(port, other)["choices"] == result["choices"]
    # A reply goes on from its beginning.
    text = choice["message"]["content"]
    start = " ".join(text.split(" ")[:3])
    begun = [*payload["messages"], {"role": "assistant", "content": start}]
    rest = request(port, dict(payload, messages=begun))["choices"][0]["message"]
    assert (start + rest["content"]).startswith(text), (text, start, rest)
    print("Passed request validation, disconnect and recovery")


def complete(port, body):
    return request(port, body, path=NEWER)


def followed(port, body):
    """The answer of /v1/responses that a client puts together from its events."""
    with contextlib.closing(connect(port, body | {"stream": True}, NEWER)) as conn:
        response = conn.getresponse()
        blocks = response.read().decode().split("\n\n")
    assert response.status == 200 and blocks.pop() == "", blocks
    items, text = [], ""
    for number, block in enumerate(blocks):
        name, data = block.split("\n")
        event = json.loads(data.removeprefix("data: "))
        kind = event["type"].removeprefix("response.")
        assert name == f"event: response.{kind}", block
        assert event["sequence_number"] == number, block
        if "response" in event:
            answer = event["response"]
            assert answer["status"] == ("in_progress" if number < 2 else kind), block
            continue
        assert event["output_index"] == len(items), block
        if kind == "output_item.added":
            item, text = event["item"], ""
        elif kind == "output_item.done":
            assert event["item"]["id"] == item["id"], block
            items.append(event["item"])
        else:
            assert event["item_id"] == item["id"], block
            text += event.get("delta", "")
            if kind.endswith(".done"):
                whole = event.get("part", event)
                assert text in (whole.get(f) for f in ("text", "arguments", "input"))
    # Half a call at the end is never done.
    rest = answer["output"][len(items) :]
    assert answer["output"][: len(items)] == items
    assert [i["status"] for i in rest] in ([], ["incomplete"]), rest
    return answer


def check_items(port, chat):
    """The newer address, with tools the way Codex offers them."""
    ask = {"input": QUESTION, "max_output_tokens": CAP}
    whole, again = complete(port, ask), followed(port, ask)
    (said,), (heard,) = whole["output"], again["output"]
    assert said["content"] == heard["content"] and said["id"] != heard["id"]
    assert said["content"][0]["text"] == chat[0]["text"]
    cut = chat[0]["finish_reason"] == "length"
    assert whole["status"] == again["status"] == ("incomplete" if cut else "completed")
    usage = whole["usage"]
    assert usage["input_tokens"] == len(chat[0]["input_ids"])
    assert usage["total_tokens"] == usage["input_tokens"] + usage["output_tokens"]
    assert 0 < again["usage"]["input_tokens_details"]["cached_tokens"]
    turns = [{"role": "user", "content": QUESTION}, said]
    ask |= {"input": [*turns, {"role": "user", "content": "Repeat it."}]}
    reply = complete(port, ask)
    assert reply["output"][0]["content"][0]["text"] == chat[1]["text"]

    tools = [
        {"type": "function", "name": "wait", "parameters": {}},
        {"type": "web_search"},
        {
            "type": "namespace",
            "name": "places",
            "tools": [TOOL["function"] | {"type": "function"}],
        },
        {"type": "custom", "name": "note", "description": "Take a note"},
    ]
    turns = [{"role": "user", "content": "Look up Recife."}]
    ask = {"input": turns, "tools": tools}
    one = {"type": "function", "namespace": "places", "name": "look_up_place"}
    whole, again = (f(port, ask | {"tool_choice": one}) for f in (complete, followed))
    (call,), (same,) = whole["output"], again["output"]
    assert call["type"] == "function_call" and call["status"] == "completed", call
    for name in ("namespace", "name", "arguments"):
        assert call[name] == same[name], (call, same)
    assert one.items() <= (call | {"type": "function"}).items()
    check_place(call["arguments"], call=True)
    # A small model may not come to the end of a free text.
    free = {"tool_choice": {"type": "custom", "name": "note"}, "max_output_tokens": 80}
    answer = followed(port, ask | free)
    (note,) = answer["output"]
    assert note["type"] == "custom_tool_call" and note["name"] == "note", note
    assert note["input"] or answer["status"] == "incomplete", answer
    # Results can have parts, too.
    result = [{"type": "input_text", "text": "It is sunny."}]
    ids = {"call_id": call["call_id"]}
    turns += [call, ids | {"type": "function_call_output", "output": result}]
    reply = complete(port, ask | {"tool_choice": "none", "max_output_tokens": 8})
    assert reply["output"][0]["content"][0]["text"], reply

    for more, reason in (
        ({"previous_response_id": "resp_1"}, "keeps no answers"),
        ({"input": [{"type": "item_reference", "id": "msg_1"}]}, "store: false"),
        ({"tools": [{"type": "file_search"}]}, "file_search"),
        ({"input": " x" * 9000}, "maximum context length"),
    ):
        refused = request(port, {"input": "Hi"} | more, path=NEWER, status=400)
        assert reason in refused["error"]["message"], refused
    # Codex has a server load its model like this.
    ready = complete(port, {"input": "", "max_output_tokens": 1})
    assert ready["status"] == "completed" and ready["usage"]["total_tokens"] == 0
    print("Passed the newer address, whole and streamed, with groups of tools")


def check_pages(port):
    """Apps that are made like web pages may use the server, web sites may not."""
    ask = {"messages": [{"role": "user", "content": QUESTION}], "max_tokens": 1}
    asked = {
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "authorization,content-type",
    }
    path = "/v1/chat/completions"
    for origin, welcome in (
        ("app://obsidian.md", True),
        ("http://localhost:3000", True),
        ("https://example.invalid", False),
        ("null", False),
    ):
        page = {"Origin": origin}
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        with contextlib.closing(conn):
            conn.request("OPTIONS", path, headers=page | asked)
            first = conn.getresponse()
            assert first.status == (204 if welcome else 403)
            names = first.headers["Access-Control-Allow-Headers"]
            assert names == (
                asked["Access-Control-Request-Headers"] if welcome else None
            )
        for body in (ask, ask | {"stream": True}, {}):
            with contextlib.closing(connect(port, body, headers=page)) as conn:
                reply = conn.getresponse()
                assert reply.status == (403 if not welcome else 200 if body else 400)
                allowed = reply.headers["Access-Control-Allow-Origin"]
                assert allowed == (origin if welcome else None)
                assert reply.read()
    print("Passed apps that are made like web pages, and refused web sites")


def check_draws(port):
    # What Qwen recommends for replies without a thinking phase.
    advice = {
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }

    def say(content, **extra):
        ask = {"messages": [{"role": "user", "content": content}], "max_tokens": 48}
        return request(port, ask | extra)["choices"][0]["message"]["content"]

    # Random choices come back with the same seed, and only then.
    story = "Tell me a story."
    assert say(story, seed=1, **advice) == say(story, seed=1, **advice)
    assert len({say(story, **advice) for _ in range(4)}) > 1
    # A list of numbers cannot go on for long without the same signs.
    count = "Count from 1 to 30."
    assert say(count, frequency_penalty=2) != say(count)
    print("Passed random choices, their seeds and penalties")


def check_stops(port):
    ask = {"messages": [{"role": "user", "content": QUESTION}], "max_tokens": CAP}
    text = request(port, ask)["choices"][0]["message"]["content"]
    # The word can start in the middle of a token.
    word = text[len(text) // 2 :][:3]
    before = text[: text.index(word)]
    for stop in (word, ["never said", word]):
        reply = request(port, ask | {"stop": stop})["choices"][0]
        assert reply["message"]["content"] == before
        assert reply["finish_reason"] == "stop"
        frames = request(port, ask | {"stop": stop, "stream": True})
        assert streamed(frames) == (before, "stop")
    assert (
        request(port, ask | {"stop": "never said"})["choices"][0]["message"]["content"]
        == text
    )
    request(port, ask | {"stop": [5]}, status=400)
    print("Passed replies that end before a text, whole and streamed")


def streamed_calls(frames):
    calls = []
    for delta in (c["delta"] for f in frames for c in f["choices"]):
        for part in delta.get("tool_calls", []):
            if "id" in part:
                assert part["index"] == len(calls) and part["id"], part
                assert part["type"] == "function", part
                calls.append(part["function"] | {"arguments": ""})
            calls[part["index"]]["arguments"] += part["function"].get("arguments", "")
    return calls


def check_tools(port):
    messages = [{"role": "user", "content": "Look up Recife."}]
    ask = {"messages": messages, "tools": [TOOL], "tool_choice": "required"}
    for extra in ({}, {"temperature": 1.5, "seed": 3}):
        choice = request(port, ask | extra)["choices"][0]
        assert choice["finish_reason"] == "tool_calls", choice
        calls = choice["message"]["tool_calls"]
        assert calls and all(c["type"] == "function" and c["id"] for c in calls)
        for call in calls:
            assert call["function"]["name"] == "look_up_place"
            check_place(call["function"]["arguments"], call=True)
        frames = request(port, ask | extra | {"stream": True})
        assert streamed_calls(frames) == [c["function"] for c in calls]
        assert streamed(frames)[1] == "tool_calls"
    # The results come back, in any order, and the reply is a text.
    results = [
        {"role": "tool", "tool_call_id": c["id"], "content": "It is sunny."}
        for c in reversed(calls)
    ]
    turns = [*messages, choice["message"], *results]
    ask |= {"messages": turns, "tool_choice": "none", "max_tokens": 8}
    choice = request(port, ask)["choices"][0]
    assert choice["message"]["content"] and "tool_calls" not in choice["message"]
    request(port, ask | {"tool_choice": {"type": "function"}}, status=400)
    # With a schema for the answer, a reply is a call or JSON. Other words are thoughts.
    say = "Say in one sentence what you are going to do before you do it."
    rules = {"role": "system", "content": say}
    either = {"messages": [rules, *messages], "tools": [TOOL], "max_tokens": 600}
    either["response_format"] = json_format(SCHEMA)
    for extra in ({}, {"temperature": 1.5, "seed": 3}, {"temperature": 1.5, "seed": 4}):
        choice = request(port, either | extra)["choices"][0]
        said, calls = (choice["message"].get(k) for k in ("content", "tool_calls"))
        if calls:
            assert said is None and choice["finish_reason"] == "tool_calls", choice
        else:
            assert choice["finish_reason"] == "stop", choice
            check_place(said)
        frames = request(port, either | extra | {"stream": True})
        assert streamed(frames) == (said or "", choice["finish_reason"])
        assert streamed_calls(frames) == [c["function"] for c in calls or []]
    print("Passed tool calls, whole and streamed, and an answer to their results")


def check_pictures(port, blind):
    """Ask about pictures, or see that the reason is given if there is no encoder."""
    files = {name: png(64, 64, color * 4096) for name, color in COLORS.items()}

    def ask(file, *more, **extra):
        first = {
            "role": "user",
            "content": [show(file), {"type": "text", "text": COLOR_QUESTION}],
        }
        return {"messages": [first, *more], "max_tokens": CAP} | extra

    if blind:
        refused = request(port, ask(files["red"]), status=400)["error"]["message"]
        assert refused == blind
        print(f"Passed without pictures: {blind}")
        return
    for name, file in files.items():
        # The pictures differ only in their colors, and all have the same size.
        reply = request(port, ask(file))
        text = reply["choices"][0]["message"]["content"]
        assert colors_in(text) == [name], (name, text)
        turns = (
            {"role": "assistant", "content": text},
            {"role": "user", "content": COLOR_QUESTION},
        )
        again = request(port, ask(file, *turns))
        assert colors_in(again["choices"][0]["message"]["content"]) == [name]
        assert again["usage"]["prompt_tokens_details"]["cached_tokens"] > 64
        assert colors_in(streamed(request(port, ask(file, stream=True)))[0]) == [name]
    noise = b"".join(hashlib.sha256(struct.pack("I", i)).digest() for i in range(60000))
    assert request(port, ask(png(800, 800, noise), max_tokens=1))["choices"]
    broken = bytearray(files["red"])
    broken[len(broken) // 2] ^= 255
    for data, message in (
        (show(bytes(broken)), "cannot be read"),
        (
            {
                "type": "image_url",
                "image_url": {"url": "https://example.invalid/a.png"},
            },
            "data: URL",
        ),
        ({"type": "input_audio", "input_audio": {}}, "only texts and pictures"),
    ):
        turn = {"messages": [{"role": "user", "content": [data]}]}
        assert message in request(port, turn, status=400)["error"]["message"]
    print("Passed pictures in requests, whole and streamed")


def reply_on(client):
    """The status and the content of the reply that comes in on a socket."""
    reply = http.client.HTTPResponse(client)
    reply.begin()
    return reply.status, json.load(reply)


def check_connections(port):
    """Clients that are gone before their turn, that stop in a request or that are slow."""
    place = ("127.0.0.1", port)
    for _ in range(300):
        with socket.create_connection(place) as client:
            # Closing now breaks the connection off instead of ending it.
            client.setsockopt(
                socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
            )
    line = b"GET /health HTTP/1.1\r\n"
    for sent in (b"", line):
        with socket.create_connection(place, timeout=10) as stuck:
            stuck.sendall(sent)
            started = time.monotonic()
            assert request(port, path="/health") == {"status": "ok"}
            assert time.monotonic() - started < 4, "a silent client holds up the others"
            assert reply_on(stuck)[0] == 408
    # A second of silence is not too long while others wait. Some clients need it.
    with (
        socket.create_connection(place, timeout=10) as slow,
        socket.create_connection(place),
    ):
        slow.sendall(line)
        time.sleep(1.2)
        slow.sendall(b"Host: localhost\r\n\r\n")
        assert reply_on(slow) == (200, {"status": "ok"})
    # Some clients wait for a word before they send a long body, as curl does.
    body = {"messages": [{"role": "user", "content": QUESTION}], "max_tokens": 1}
    body = json.dumps(body | {"user": "x" * 3000000}).encode()
    for size, status in ((len(body), 200), (1 << 29, 413)):
        head = (
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
            "Content-Type: application/json\r\nExpect: 100-continue\r\n"
            f"Content-Length: {size}\r\n\r\n"
        )
        with socket.create_connection(place, timeout=10) as polite:
            polite.sendall(head.encode())
            if status == 200:
                word = polite.makefile("rb")
                assert word.readline() + word.readline() == (
                    b"HTTP/1.1 100 Continue\r\n\r\n"
                )
                polite.sendall(body)
            code, reply = reply_on(polite)
            assert code == status and (
                status == 200 or "larger" in reply["error"]["message"]
            )
    # Others send it in chunks and do not say how long it is.
    with contextlib.closing(
        http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    ) as pieces:
        pieces.request(
            "POST",
            "/v1/chat/completions",
            iter([body[:9], body[9:2000000], body[2000000:]]),
            {"Content-Type": "application/json"},
        )
        assert json.load(pieces.getresponse())["choices"]
    print("Passed broken, silent and slow connections, and a long request")


def check_busy(port):
    """While a reply runs, others hear that the server is there, or wait their turn."""
    ask = {"messages": [{"role": "user", "content": QUESTION}], "max_tokens": CAP}
    alone = request(port, ask)["choices"]
    long = json_format({"type": "string", "minLength": 2000})
    with contextlib.closing(
        connect(
            port, ask | {"response_format": long, "max_tokens": 300, "stream": True}
        )
    ) as busy:
        reply = busy.getresponse()
        assert reply.readline().startswith(b"data: ")
        with contextlib.closing(connect(port, ask)) as waiting:
            for path in ("/health", "/v1/models"):
                assert request(port, path=path)
            told = time.monotonic()
            assert reply.read().endswith(b"data: [DONE]\n\n")
            assert time.monotonic() - told > 0.1, "the answers waited for the reply"
            assert json.load(waiting.getresponse())["choices"] == alone
    print("Passed small questions while a reply runs")


def json_format(schema):
    return {"type": "json_schema", "json_schema": {"name": "a", "schema": schema}}


def check_json(port):
    ask = {
        "messages": [{"role": "user", "content": "Describe Recife as JSON."}],
        "response_format": json_format(SCHEMA),
    }
    for extra in ({}, {"temperature": 1.5, "seed": 3}, {"temperature": 5, "seed": 4}):
        reply = request(port, ask | extra)
        choice = reply["choices"][0]
        assert choice["finish_reason"] == "stop"
        check_place(choice["message"]["content"])
        frames = request(port, ask | extra | {"stream": True})
        assert streamed(frames) == (choice["message"]["content"], "stop")
    # A value goes on from its beginning, if it fits so far.
    begun = [*ask["messages"], choice["message"]]
    whole = request(port, dict(ask, messages=begun))
    assert whole["choices"][0]["message"]["content"] == ""
    assert whole["usage"]["completion_tokens"] == 0
    for start in ('{"city": "Rec', '{\r\n    "city" :  "Rec'):
        begun[-1] = {"role": "assistant", "content": start}
        rest = request(port, dict(ask, messages=begun))["choices"][0]["message"]
        check_place(start + rest["content"])
    begun[-1] = {"role": "assistant", "content": "Here it is:"}
    refused = request(port, dict(ask, messages=begun), status=400)["error"]
    assert "no reply under the schema starts like that" in refused["message"]
    # The same conversation goes on without a schema.
    turns = [*ask["messages"], choice["message"], {"role": "user", "content": "Why?"}]
    assert request(port, {"messages": turns, "max_tokens": 4})["choices"]
    # A limit cuts off a reply under a schema like any other.
    long = QUESTION * 3
    cut = dict(ask, response_format=json_format({"const": long}), max_tokens=3)
    reply = request(port, cut)
    text = reply["choices"][0]["message"]["content"]
    assert text and json.dumps(long).startswith(text)
    assert reply["usage"]["completion_tokens"] == 3
    assert reply["choices"][0]["finish_reason"] == "length"
    assert streamed(request(port, cut | {"stream": True})) == (text, "length")
    # Any object will do here, and a small model may not come to its end.
    bare = dict(ask, response_format={"type": "json_object"}, max_tokens=60)
    choice = request(port, bare)["choices"][0]
    text = choice["message"]["content"]
    assert text.startswith("{"), text
    assert choice["finish_reason"] == "length" or type(json.loads(text)) is dict
    # No text of two characters matches this pattern.
    stuck = json_format({"type": "string", "pattern": "^abc$", "maxLength": 2})
    error = request(port, dict(ask, response_format=stuck), status=500)["error"]
    assert "no token fits" in error["message"]
    frames = request(port, dict(ask, response_format=stuck, stream=True))
    assert frames[-1]["error"]["message"] == error["message"]
    check_place(request(port, ask)["choices"][0]["message"]["content"])
    print("Passed JSON replies under a schema, whole and streamed")


def check_thinking(port):
    """Requests to a server that lets its model think unless they say otherwise."""
    messages = [{"role": "user", "content": "Is 91 a prime number?"}]
    ask = {"messages": messages, "seed": 1}

    def reply(body):
        whole = request(port, body)
        message = whole["choices"][0]["message"]
        return message, whole["usage"], message.get("reasoning_content")

    message, usage, thoughts = reply(ask)
    text = message["content"]
    assert thoughts and text and "think>" not in thoughts + text, message
    spent = usage["completion_tokens_details"]["reasoning_tokens"]
    assert 0 < spent < usage["completion_tokens"]
    frames = request(port, ask | {"stream": True})
    assert streamed(frames)[0] == text
    assert streamed(frames, "reasoning_content")[0] == thoughts
    deltas = [f["choices"][0]["delta"] for f in frames]
    fields = [name for d in deltas for name in d if name != "role" and d[name]]
    assert fields == sorted(fields, reverse=True), "a thought after the text began"

    # Without a wish or without room, the answer comes at once.
    for less in ({"reasoning_effort": "none"}, {"max_tokens": 100}):
        message, usage, thoughts = reply(ask | less)
        assert message["content"] and not thoughts, message
        assert "completion_tokens_details" not in usage
    message, usage, thoughts = reply(ask | {"thinking_budget": 5})
    assert message["content"] and "the limited time" in thoughts, message
    assert 5 < usage["completion_tokens_details"]["reasoning_tokens"] < 40

    # What the reply must be counts only behind the thoughts.
    place = [{"role": "user", "content": "Describe Recife as JSON."}]
    schema = {"response_format": json_format(SCHEMA)}
    message, _, thoughts = reply(ask | {"messages": place} | schema)
    assert thoughts
    check_place(message["content"])

    # The model goes on with its work, and sees what it thought before the call.
    work = [{"role": "user", "content": "Look up Recife."}]
    tools = {"tools": [TOOL], "tool_choice": "required"}
    message, before, thoughts = reply(ask | {"messages": work} | tools)
    calls = message["tool_calls"]
    assert thoughts and message["content"] is None and calls
    for call in calls:
        check_place(call["function"]["arguments"], call=True)
        work += [message] if call is calls[0] else []
        work.append({"role": "tool", "tool_call_id": call["id"], "content": "Sunny."})
    tools["tool_choice"] = "none"
    message, after, _ = reply(ask | {"messages": work} | tools)
    assert message["content"]
    # Some models can only go back to certain places, such as the end of a message.
    kept = after["prompt_tokens_details"]["cached_tokens"]
    assert kept > before["prompt_tokens"] - 40, (kept, before)

    # The newer address gives them as a summary to those who want one.
    short = {"seed": 1, "thinking_budget": 40}
    old, _, thoughts = reply({"messages": messages} | short)
    body = {"input": messages, "reasoning": {"summary": "auto"}} | short
    for answer in (complete(port, body), followed(port, body)):
        thought, said = answer["output"]
        assert thought["summary"] == [{"type": "summary_text", "text": thoughts}]
        assert said["content"][0]["text"] == old["content"]
    turns = [*messages, thought, said, {"role": "user", "content": "Are you sure?"}]
    again = complete(port, body | {"input": turns, "reasoning": {"effort": "none"}})
    assert [i["type"] for i in again["output"]] == ["message"]
    print("Passed thoughts before texts, JSON and calls, and their limits")


def check_turns(port, log):
    """Two conversations take turns, and none of them is read again."""
    codes = {"Porto": "4711", "Lima": "8246"}
    talks = {}
    for town, code in codes.items():
        notes = [f"Note {i} from {town}: the tram was on time." for i in range(60)]
        notes[20] = f"The code of the door in {town} is {code}."
        talks[town] = [{"role": "user", "content": "\n".join(notes)}]
        talks[town].append({"role": "assistant", "content": "I have read the notes."})
    for turn in range(2):
        for town, talk in talks.items():
            question = f"What is the code of the door in {town}?"
            talk.append({"role": "user", "content": question})
            reply = request(port, {"messages": talk, "max_tokens": 40})
            text = reply["choices"][0]["message"]["content"]
            assert codes[town] in text, text
            talk.append({"role": "assistant", "content": text})
            usage = reply["usage"]
            known = usage["prompt_tokens_details"]["cached_tokens"]
            assert known < 100 if turn == 0 else known > 700, (turn, town, usage)
            moved = next_line(log)
            told = moved.startswith("Conversations • ") and "read in" in moved
            assert told == (turn == 1), moved
            while "ms first token" not in moved:
                moved = next_line(log)
    print("Passed two conversations that take turns")


def check_names(port, log):
    names = [m["id"] for m in request(port, path="/v1/models")["data"]]
    assert names == ["small", "default_model"]
    ask = {"messages": [{"role": "user", "content": QUESTION}], "max_tokens": 1}
    assert request(port, ask)["model"] == "small"
    box = {"Host": f"host.docker.internal:{port}"}
    assert request(port, ask | {"model": names[1]}, headers=box)["model"] == names[1]
    request(port, ask | {"model": "blood-runner"}, status=400)
    # The server notices that nobody waits for a long reply any more.
    long = json_format({"type": "string", "minLength": 2000})
    with contextlib.closing(
        connect(port, {"messages": ask["messages"], "response_format": long})
    ):
        pass
    while next_line(log) != "the client left\n":
        pass
    assert request(port, ask)["choices"]
    print("Passed other model names, a container's host name and a client that left")


def check_cli(exe):
    for args in (
        ["--serve", "65536"],
        ["--serve", "0", "--chat"],
        ["--temperature", "-1", "hi"],
        ["--ctx", "0", "hi"],
        ["--raw", "--chat"],
        ["--batch", "--chat"],
        ["--batch", "--stdin"],
        ["--tokenize-chat", "--raw", "hi"],
        ["--tokenize-chat", "--tokenize", "hi"],
        ["--top-k", "257", "hi"],
        ["--top-p", "1.1", "hi"],
        ["--seed"],
        ["--alias", "a", "hi"],
        ["--serve", "0", "--schema", "a.json"],
        ["--schema", "/nowhere/a.json", "hi"],
        ["--serve", "0", "--image", "a.png"],
        ["--raw", "--image", "a.png", "hi"],
        ["--image-tokens", "63", "hi"],
        ["--mmproj", "/nowhere/a.gguf", "hi"],
    ):
        cli(exe, *args, error=True)
    with socket.create_server(("127.0.0.1", 0)) as taken:
        port = taken.getsockname()[1]
        reason = cli(exe, "--serve", str(port), error=True)
        assert f"cannot listen on port {port}" in reason
    assert "--schema expects a file" in cli(exe, "--schema", "", "hi", error=True)
    nowhere = cli([exe[0]], "--model", "/nowhere/a.gguf", "hi", error=True)
    assert "no model at '/nowhere/a.gguf'" in nowhere
    assert "--schema FILE" in cli(exe, "--help", "--schema", "/nowhere/a.json")
    presets = json.loads(cli([exe[0]], "--list-models", "--json"))
    assert all(set(item) == {"name", "path"} for item in presets)
    info = json.loads(cli(exe, "--inspect", "--json"))
    assert info["parameters"] > 0
    print(
        f"Loaded metadata for {info['architecture']} with {info['parameters']} parameters"
    )
    tokens = json.loads(cli(exe, "--tokenize", "--stdin", text="🦙\nOlá"))
    assert len(tokens) > 1 and min(tokens) >= 0 and max(tokens) < info["vocab_size"]
    chat = [
        json.loads(line)
        for line in cli(
            exe,
            "--chat",
            "--json",
            "-n",
            str(CAP),
            text=f"{QUESTION}\nRepeat it.\n/reset\n{QUESTION}\n/exit\nIgnored\n",
        ).splitlines()
    ]
    assert len(chat) == 3 and chat[0]["text"]
    assert json.loads(cli(exe, "--tokenize-chat", QUESTION)) == chat[0]["input_ids"]
    assert chat[0]["cached_tokens"] == chat[2]["cached_tokens"] == 0
    assert chat[1]["cached_tokens"] > 0
    assert chat[0]["output_ids"] == chat[2]["output_ids"]
    assert cli(exe, "--stdin", "-n", str(CAP), text=QUESTION) == chat[0]["text"] + "\n"
    prompts = f"{QUESTION}\n\n/exit\n \n{QUESTION}\n"
    output = cli(exe, "--batch", "-n", "4", text=prompts)
    batch = [json.loads(line) for line in output.splitlines()]
    assert len(batch) == 3 and all(row["cached_tokens"] == 0 for row in batch)
    assert batch[0]["input_ids"] == batch[2]["input_ids"] == chat[0]["input_ids"]
    assert batch[0]["output_ids"] == batch[2]["output_ids"] == chat[0]["output_ids"][:4]
    # A line that has no reply does not stop the others.
    prompts = f"{QUESTION}\n{' x' * 400}\n{QUESTION}\n"
    short = subprocess.run(
        [*exe, "--batch", "--ctx", "128", "-n", "4"],
        input=prompts,
        text=True,
        capture_output=True,
        check=False,
        timeout=60,
    )
    rows = [json.loads(line) for line in short.stdout.splitlines()]
    assert short.returncode == 1 and "1 line has no reply" in short.stderr
    assert len(rows) == 3 and "does not fit" in rows[1]["error"]
    assert rows[0]["output_ids"] == rows[2]["output_ids"] == batch[0]["output_ids"]
    exhausted = json.loads(cli(exe, "--raw", "--ctx", "2", "--json", "Hello"))
    assert exhausted["finish_reason"] == "context" and len(exhausted["output_ids"]) == 1
    assert "context" in cli(exe, "--ctx", "2", QUESTION, error=True)
    sampled = cli(
        exe,
        "--chat",
        "--json",
        "--temperature",
        "0.8",
        "--top-k",
        "10",
        "--seed",
        "17",
        "-n",
        "8",
        text="Tell a story.\n/reset\nTell a story.\n",
    )
    a, b = map(json.loads, sampled.splitlines())
    assert len(a["output_ids"]) and a["output_ids"] == b["output_ids"]
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder, "schema.json")
        for text, message in (
            ("", f"{file} is empty"),
            ("{", f"near byte 1 of {file}"),
            ("{} {}", f"{file} has more than one schema"),
            ('{"type":"text"}', "unknown type 'text' at #"),
            ('{"minimum":"3"}', f"near byte 11 of {file}"),
            ("false", "no value fits the schema"),
        ):
            file.write_text(text)
            assert message in cli(exe, "--schema", str(file), "hi", error=True), text
        file.write_text(json.dumps(SCHEMA))
        rule = ["--schema", str(file), "--temperature", "1.5", "--seed"]
        for seed in "123":
            check_place(cli(exe, *rule, seed, "Describe Recife as JSON."))
        rows = cli(exe, *rule, "4", "--chat", "--json", text="Recife?\nAnd Natal?\n")
        assert len(rows.splitlines()) == 2
        for row in map(json.loads, rows.splitlines()):
            assert row["finish_reason"] == "stop" and row["stop_id"] is None
            check_place(row["text"])
        file.write_text('{"type":"string","minLength":2000}')
        for limit, reason in ((["-n", "5"], "length"), (["--ctx", "128"], "context")):
            cut = cli(exe, "--schema", str(file), *limit, "--json", "Tell a story.")
            assert json.loads(cut)["finish_reason"] == reason
    print(
        "Passed CLI flags, Unicode, context bounds, chat cache, reset, seeded sampling and schemas"
    )
    return chat


def check_thoughts(exe):
    """Let the model think on the command line, and say whether it can."""
    ask = [*exe, "--think", "high", "--ctx", "1024", "--seed", "1"]
    p = subprocess.run(
        [*ask, "Is 91 a prime number?"],
        text=True,
        capture_output=True,
        check=False,
        timeout=60,
    )
    if p.returncode:
        assert "this model does not think" in p.stderr, p.stderr
        return False
    assert p.stdout.strip() and p.stderr.strip()
    assert "think>" not in p.stdout + p.stderr
    print("Passed thoughts on the command line")
    return True


def check_shown(exe):
    """Show pictures to the CLI. Return the reason if the model cannot see any."""
    with tempfile.TemporaryDirectory() as folder:
        red, blue = (Path(folder, f"{name} one.png") for name in ("red", "blue"))
        red.write_bytes(png(64, 64, COLORS["red"] * 4096))
        blue.write_bytes(png(64, 64, COLORS["blue"] * 4096))
        try:
            text = cli(exe, "--image", str(red), COLOR_QUESTION)
        except subprocess.CalledProcessError as error:
            reason = error.stderr.removeprefix("blood-runner: ").strip()
            assert reason.startswith(BLIND), reason
            return reason
        assert colors_in(text) == ["red"], text
        escaped = str(blue).replace(" ", "\\ ")
        lines = f"{COLOR_QUESTION}\n/image {escaped}\n{COLOR_QUESTION}\n"
        rows = cli(exe, "--chat", "--json", "--image", str(red), text=lines)
        rows = [json.loads(row) for row in rows.splitlines()]
        assert [colors_in(row["text"]) for row in rows] == [["red"], ["blue"]], rows
        assert rows[1]["cached_tokens"] > 64
        nowhere = cli(exe, "--image", f"{folder}/none.png", "hi", error=True)
        assert "cannot read" in nowhere
        red.write_text("no picture")
        assert "must be a PNG" in cli(exe, "--image", str(red), "hi", error=True)
    print("Passed pictures on the command line and in a chat")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metal", action="store_true", help="test GPU inference")
    parser.add_argument("--bin", type=Path, default=ROOT / "blood-runner")
    parser.add_argument("--model", help="preset name or local path")
    args = parser.parse_args()
    exe = [args.bin.resolve()]
    if args.model:
        exe += ["--model", args.model]
    if args.metal:
        exe.append("--metal")
    turns = check_cli(exe)
    # Before the server starts, because a Mac may not have room for a model twice.
    blind = check_shown(exe)
    thinks = check_thoughts(exe)
    with server(exe) as (port, _):
        check_api(port, turns)
        check_pages(port)
        check_json(port)
        check_draws(port)
        check_stops(port)
        check_tools(port)
        check_pictures(port, blind)
        check_busy(port)
        check_connections(port)
    with server(exe, "--alias", "small,default_model", "--stats") as (port, log):
        check_names(port, log)
    with server(exe, size=1024) as (port, _):
        check_items(port, turns)
    if args.metal:
        with server(exe, "--stats", size=4096) as (port, log):
            check_turns(port, log)
    if thinks:
        with server(exe, "--think", "high", size=2048) as (port, _):
            check_thinking(port)
    print("Passed. Test server stopped.")
