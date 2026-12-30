"""Run the program and ask its server. The checks in this folder share this."""

import base64
import contextlib
import http.client
import json
import re
import selectors
import struct
import subprocess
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
