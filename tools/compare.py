"""Time Blood Runner and llama.cpp on this Mac with the same model file, prompts and limits.

Every setup gets a fresh server in every round, one at a time, and the order changes from round to
round. The questions and the long texts come from public sources at fixed versions, picked by rules
that were set before the first run. Needs Python 3.9 or later and nothing else.

    python3 tools/compare.py run --model FILE --out result.json \\
        --setup "Blood Runner=./blood-runner" \\
        --setup "llama.cpp=/path/to/llama-server --fit-target 128 --cache-ram 0"
    python3 tools/compare.py show result.json
"""

import argparse
import contextlib
import hashlib
import json
import math
import os
import platform
import shlex
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from http.client import HTTPException
from pathlib import Path

HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
GITHUB = "https://raw.githubusercontent.com"
# MT-Bench: eight kinds of questions with ten each, numbered from 81. Every question has a second
# turn that builds on the first reply.
QUESTIONS = (
    "lm-sys/FastChat/587d5cfa1609a43d192cedb8441cac3c17db105d",
    "fastchat/llm_judge/data/mt_bench/question.jsonl",
    "119565adbab82227089cefdb44c8d7e2cf04dc0a0ec233634c82e7d4e2a944f7",
)
# The manual of llama.cpp's server, as an example of a long technical text.
MANUAL = (
    "ggml-org/llama.cpp/6a1e889f728c662bff50916d71152465b059c69f",
    "tools/server/README.md",
    "a95d32e0fa8e4b0ef71e9fe1cc9f8aa304b455326ab80cceec979a1483bdcb53",
)
WARM_UP = "Count from 1 through 30, separated by commas. Only give the list."


def fetch(version, path, digest):
    with urllib.request.urlopen(f"{GITHUB}/{version}/{path}", timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise SystemExit(f"{path} is not the expected version")
    return data.decode()


def questions(places):
    """The questions at these places of every category, both turns."""
    rows = [json.loads(line) for line in fetch(*QUESTIONS).splitlines()]
    return {
        f"{row['category']} {row['question_id']}": row["turns"]
        for row in rows
        if (row["question_id"] - 81) % 10 in places
    }


def documents(*spans):
    """Parts of the manual that do not overlap, each with a request and a follow-up."""
    manual = fetch(*MANUAL)
    # The text names a control token of the models. llama.cpp would read it as one, and Blood
    # Runner takes everything in a message as plain text.
    return {
        f"characters {first} to {last}": [
            manual[first:last].replace("<think>", "think")
            + "\n\nSummarize this part of a manual in five sentences.",
            "Which part of it matters most to a beginner, and why?",
        ]
        for first, last in spans
    }


# For each test: tokens of context, tokens per reply and the conversations. The settings for
# llama.cpp were chosen with the "tune" tests, which share no prompt with the other two.
TESTS = {
    "questions": (8192, 256, lambda: questions((0, 1))),
    "documents": (
        32768,
        128,
        lambda: documents((0, 3300), (3300, 13300), (13300, 43300), (43300, 133300)),
    ),
    "tune-questions": (8192, 128, lambda: questions((9,))),
    "tune-documents": (32768, 128, lambda: documents((133300, 163300))),
}


def load_test(name):
    ctx, limit, conversations = TESTS[name]
    return ctx, limit, conversations()


def runs_llama(setup):
    return Path(shlex.split(setup)[0]).name == "llama-server"


def command(setup, model, ctx, port):
    """The full command line. Both programs serve one client and skip the thinking phase."""
    if runs_llama(setup):
        fixed = ["--ctx-size", str(ctx), "--parallel", "1", "--reasoning", "off"]
        fixed += ["--host", "127.0.0.1", "--port", str(port)]
    else:
        fixed = ["--metal", "--ctx", str(ctx), "--serve", str(port)]
    # The last one counts if an option comes twice, so a setup cannot change these.
    return [*shlex.split(setup), "--model", str(model), *fixed]


def free_port():
    with socket.create_server(("127.0.0.1", 0)) as probe:
        return probe.getsockname()[1]


def post(server, path, payload):
    return HTTP.open(
        urllib.request.Request(
            f"{server}{path}", json.dumps(payload).encode(), {"Content-Type": "application/json"}
        ),
        timeout=600,
    )


def ask(server, messages, limit):
    """Stream one reply and note when its pieces arrive.

    The speed is that of the tokens after the first piece. A token that ends the reply has no
    text and does not count. If several tokens make up the first piece, as in some emoji, the
    speed comes out a little too high, for both programs.
    """
    payload = {
        "messages": messages,
        "temperature": 0,
        "max_tokens": limit,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    started = time.perf_counter()
    times, text, usage, finish = [], [], None, None
    with post(server, "/v1/chat/completions", payload) as response:
        for line in response:
            now = time.perf_counter() - started
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            chunk = json.loads(line[5:])
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices", []):
                finish = choice.get("finish_reason") or finish
                piece = choice["delta"].get("content")
                if piece:
                    text.append(piece)
                    times.append(now)
    if not usage or not finish or len(times) < 2:
        raise RuntimeError(f"incomplete reply: {usage}, {finish}, {text}")
    shown = usage["completion_tokens"] - (finish == "stop")
    return {
        "prompt_tokens": usage["prompt_tokens"],
        "known_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
        "tokens": shown,
        "pieces": len(times),
        "finish": finish,
        "first_s": round(times[0], 4),
        "last_s": round(times[-1], 4),
        "tokens_per_s": round((shown - 1) / (times[-1] - times[0]), 2),
        "text": "".join(text),
    }


@contextlib.contextmanager
def held_back(*signals):
    """Put off these signals until the block ends. Those that are ignored stay so."""
    came = []
    active = [number for number in signals if signal.getsignal(number) != signal.SIG_IGN]
    before = {number: signal.signal(number, lambda n, _: came.append(n)) for number in active}
    try:
        yield
    finally:
        for number, handler in before.items():
            signal.signal(number, handler)
        for number in came:
            signal.raise_signal(number)


@contextlib.contextmanager
def serving(setup, model, ctx):
    """Run one server until the block ends, on a port of its own. Gives its address and process."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_ARG_", "GGML_"))}
    with tempfile.TemporaryDirectory() as folder:
        log = Path(folder) / "log"
        port = free_port()
        line = command(setup, model, ctx, port)
        server = None
        try:
            # Ctrl-C must not come between the start of the server and the knowledge of it.
            with log.open("w") as out, held_back(signal.SIGINT, signal.SIGTERM):
                server = subprocess.Popen(line, stdout=out, stderr=out, env=env)
            address = f"http://127.0.0.1:{port}"
            wait_until_ready(server, address)
            if not listens(server.pid, port):
                raise RuntimeError("another program answers on this port")
            yield address, server.pid
            if server.poll() is not None:
                raise RuntimeError("the server stopped before the end of the test")
        except (OSError, HTTPException, RuntimeError, ValueError) as error:
            tail = " ".join(log.read_text(errors="replace")[-600:].split())
            raise RuntimeError(f"{error}. End of its log: {tail}") from error
        finally:
            if server:
                stop(server)


def listens(pid, port):
    line = ["lsof", "-nP", "-a", "-p", str(pid), f"-iTCP:{port}", "-sTCP:LISTEN"]
    return subprocess.run(line, stdout=subprocess.DEVNULL, check=False).returncode == 0


def stop(server):
    # The server must have its order to stop before anything can come in between.
    server.terminate()
    with held_back(signal.SIGINT, signal.SIGTERM):
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


def wait_until_ready(server, address):
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError("the server stopped while it started")
        try:
            with HTTP.open(f"{address}/health", timeout=2) as response:
                if json.load(response).get("status") == "ok":
                    return
        except OSError:
            time.sleep(0.1)
    raise RuntimeError("the server was not ready within five minutes")


def output(*command):
    """What a system tool prints, with a point in decimal numbers in every language."""
    return subprocess.check_output(command, text=True, env={**os.environ, "LC_ALL": "C"}).strip()


def machine_state(server):
    """Swap in use, macOS's memory warning level and the processor cores that others keep busy."""
    swap = output("sysctl", "-n", "vm.swapusage")
    level = output("sysctl", "-n", "kern.memorystatus_vm_pressure_level")
    busy = 0.0
    for line in output("ps", "-axo", "pid=,%cpu=").splitlines():
        pid, cpu = line.split()
        if int(pid) != server:
            busy += float(cpu) / 100
    return {
        "swap_mib": float(swap.split("used = ")[1].split("M")[0]),
        "memory_level": int(level),
        "other_cores": round(busy, 1),
    }


def quiet_state(server):
    """The state once other programs use less than one core, or after a minute of waiting."""
    deadline = time.monotonic() + 60
    while (state := machine_state(server))["other_cores"] >= 1 and time.monotonic() < deadline:
        time.sleep(2)
    return state


def measure(setup, model, test):
    """Start a server, let it answer every conversation, stop it."""
    ctx, limit, conversations = test
    replies = {}
    try:
        with serving(setup, model, ctx) as (server, pid):
            before = quiet_state(pid)
            for _ in range(2):
                ask(server, [{"role": "user", "content": WARM_UP}], 32)
            for name, turns in conversations.items():
                messages, rows = [], []
                for turn in turns:
                    messages.append({"role": "user", "content": turn})
                    rows.append(ask(server, messages, limit))
                    messages.append({"role": "assistant", "content": rows[-1]["text"]})
                replies[name] = rows
            return {"replies": replies, "before": before, "after": machine_state(pid)}
    except RuntimeError as error:
        return {"error": f"{error}", "replies": replies}


def template(server, question):
    """The full text that llama.cpp gives the model for a first message."""
    messages = [{"role": "user", "content": question}]
    with post(server, "/apply-template", {"messages": messages}) as reply:
        return json.load(reply)["prompt"]


def check_inputs(llama, blood, model, conversations):
    """Make sure that both programs turn the first messages into the same tokens."""
    with serving(llama, model, 2048) as (server, _):
        for name, (question, *_) in conversations.items():
            text = {"content": template(server, question), "parse_special": True}
            with post(server, "/tokenize", text) as reply:
                expected = json.load(reply)["tokens"]
            args = [shlex.split(blood)[0], "--model", str(model), "--tokenize-chat", question]
            if json.loads(subprocess.check_output(args)) != expected:
                raise SystemExit(f"{name}: the two programs read different tokens")
    print(f"Both programs read the same tokens in {len(conversations)} prompts", flush=True)


def starts(pieces):
    """The pieces of a text by the byte where they start, with nothing after the last one."""
    places, at = {}, 0
    for piece in [*pieces, b""]:
        places[at] = piece
        at += len(piece)
    return places


def find_split(server, text, tokens):
    """Where llama.cpp's reply parts from another text, and how likely it finds both tokens."""
    theirs = starts(bytes(token["bytes"]) for token in tokens)
    whole = b"".join(theirs.values())
    if text.encode() == whole:
        return None
    with post(server, "/tokenize", {"content": text, "with_pieces": True}) as reply:
        pieces = [token["piece"] for token in json.load(reply)["tokens"]]
    ours = starts(bytes(piece) if isinstance(piece, list) else piece.encode() for piece in pieces)
    parted = len(os.path.commonprefix([text.encode(), whole]))
    at = max(place for place in theirs if place <= parted and place in ours)
    number = sorted(theirs).index(at)
    options = tokens[number]["top_logprobs"] if number < len(tokens) else []
    chances = {bytes(o["bytes"]): round(math.exp(o["logprob"]), 4) for o in reversed(options)}
    return {
        "after_characters": len(whole[:at].decode(errors="replace")),
        "llama": theirs[at].decode(errors="replace"),
        "llama_probability": chances.get(theirs[at]),
        "other": ours[at].decode(errors="replace"),
        "other_probability": chances.get(ours[at]),
    }


def splits(args):
    """Where two setups write different texts, see how likely llama.cpp finds either word."""
    result = json.loads(args.file.read_text())
    ctx, limit, conversations = load_test(args.test)
    texts = {
        name: rows[0]["text"]
        for run in result["runs"]
        if (run["round"], run["setup"], run["test"]) == (1, args.setup, args.test)
        for name, rows in run["replies"].items()
    }
    found = {}
    with serving(result["setups"][args.reference], args.model, ctx) as (server, _):
        for name, text in texts.items():
            question = {
                "prompt": template(server, conversations[name][0]),
                "n_predict": limit,
                "temperature": 0,
                "n_probs": 10,
                "cache_prompt": False,
            }
            with post(server, "/completion", question) as reply:
                tokens = json.load(reply)["completion_probabilities"]
            found[name] = find_split(server, text, tokens)
            print(f"{name:28} {found[name] or 'the same text'}", flush=True)
    result.setdefault("splits", {})[f"{args.setup} / {args.reference} / {args.test}"] = found
    args.file.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n")


def run(args):
    setups = dict(entry.split("=", 1) for entry in args.setup)
    if not setups:
        raise SystemExit("Name at least one --setup")
    programs = {shlex.split(setup)[0] for setup in setups.values()}
    llama = next((setup for setup in setups.values() if runs_llama(setup)), None)
    blood = next((setup for setup in setups.values() if not runs_llama(setup)), None)
    result = {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "chip": output("sysctl", "-n", "machdep.cpu.brand_string"),
        "memory_bytes": int(output("sysctl", "-n", "hw.memsize")),
        "macos": platform.mac_ver()[0],
        "model": args.model.name,
        "programs": {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in programs},
        "setups": setups,
        "rounds": args.rounds,
        "runs": [],
    }
    tests = {name: load_test(name) for name in args.tests}
    result["tests"] = {
        name: {"context": ctx, "limit": limit, "conversations": list(conversations)}
        for name, (ctx, limit, conversations) in tests.items()
    }
    for _, _, conversations in tests.values() if llama and blood else ():
        check_inputs(llama, blood, args.model, conversations)
    names = list(setups)
    for number in range(args.rounds):
        # The one that starts a round goes last in the next.
        first = number % len(names)
        for name in names[first:] + names[:first]:
            for test, details in tests.items():
                done = measure(setups[name], args.model, details)
                result["runs"].append({"round": number + 1, "setup": name, "test": test, **done})
                args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n")
                print(f"{number + 1} {test:15} {name:28} {line(done)}", flush=True)


def line(done):
    """One run in a few numbers: medians for new prompts and for follow-ups."""
    if "error" in done:
        return "FAILED " + done["error"][:300]
    parts = []
    for turn, label in enumerate(("new", "follow-up")):
        rows = [replies[turn] for replies in done["replies"].values() if len(replies) > turn]
        if rows:
            first = statistics.median(row["first_s"] for row in rows)
            speed = statistics.median(row["tokens_per_s"] for row in rows)
            parts.append(f"{label} {first:.3f} s, {speed:.1f} tok/s")
    rows = [row for replies in done["replies"].values() for row in replies]
    whole = sum(row["last_s"] for row in rows)
    tokens = sum(row["tokens"] for row in rows)
    state = done["after"]
    return (
        f"{'; '.join(parts)}; {tokens} tokens in {whole:.1f} s; swap {state['swap_mib']:.0f} MiB, "
        f"level {state['memory_level']}, others {done['before']['other_cores']}"
    )


def middle(rounds, field):
    return statistics.median(row[field] for row in rounds)


def gather(result, test):
    """The replies of every setup at every place of a test, one for each round."""
    found = {}
    for done in result["runs"]:
        if done["test"] == test and "error" not in done:
            places = found.setdefault(done["setup"], {})
            for name, rows in done["replies"].items():
                for turn, row in enumerate(rows):
                    places.setdefault((name, turn), []).append(row)
    return found


def print_table(head, rows):
    print("\n| " + " | ".join(head) + " |")
    print("| --- |" + " ---: |" * (len(head) - 1))
    for row in rows:
        print("| " + " | ".join(row) + " |")


def show_speeds(details, found):
    """Medians over the replies of a test, each of them the median of its rounds."""
    names = details["conversations"]
    lengths = {name: next(iter(found.values()))[name, 0][0]["prompt_tokens"] for name in names}
    # Long texts get a column each, and many short questions share one.
    if len(names) > 4:
        columns = {f"{min(lengths.values())} to {max(lengths.values())} tokens": names}
    else:
        columns = {f"{lengths[name]:,} tokens": [name] for name in names}
    head = ["Setup", *(f"First text, {title}" for title in columns), "First text, follow-up"]
    rows = []
    for setup, places in found.items():
        groups = [[(name, 0) for name in group] for group in columns.values()]
        groups.append([(name, 1) for name in names])
        waits = [statistics.median(middle(places[at], "first_s") for at in g) for g in groups]
        speeds = [middle(rounds, "tokens_per_s") for rounds in places.values()]
        single = [
            statistics.median(rounds[number]["tokens_per_s"] for rounds in places.values())
            for number in range(min(map(len, places.values())))
        ]
        rows.append([setup, *(f"{wait:.2f} s" for wait in waits)])
        rows[-1] += [f"{statistics.median(speeds):.1f}", f"{min(single):.1f} to {max(single):.1f}"]
    print_table([*head, "Tokens per second", "In single rounds"], rows)


def show_ratios(ours, others):
    """Set two setups against each other reply by reply, and one against the best of the others."""
    rows = []
    for name, places in ours.items():
        for rival in [*others, *(["the best of these for each reply"] if len(others) > 1 else [])]:
            rivals = [others[rival]] if rival in others else list(others.values())
            speed, wait = [], []
            for at, rounds in places.items():
                best = max(middle(other[at], "tokens_per_s") for other in rivals)
                speed.append(middle(rounds, "tokens_per_s") / best)
                soonest = min(middle(other[at], "first_s") for other in rivals)
                wait.append(middle(rounds, "first_s") / soonest)
            cells = [
                f"{statistics.median(ratios):.2f} ({min(ratios):.2f} to {max(ratios):.2f})"
                for ratios in (speed, wait)
            ]
            rows.append([f"{name} / {rival}", *cells])
    print_table(["Reply by reply", "Writing speed", "Wait for the first text"], rows)


def show_work(found):
    """Whether the setups had as much to do, and whether tokens arrived one at a time."""
    rows = []
    for setup, places in found.items():
        every = [(turn, row) for (_, turn), rounds in places.items() for row in rounds]
        read = [row["prompt_tokens"] - row["known_tokens"] for turn, row in every if turn]
        cells = [f"{statistics.median(read):.0f} ({min(read)} to {max(read)})"]
        cells += [f"{sum(row[field] for _, row in every):,}" for field in ("tokens", "pieces")]
        rows.append([setup, *cells])
    print_table(["Work", "New tokens in a follow-up", "Tokens written", "Pieces of text"], rows)


def show(args):
    result = json.loads(args.file.read_text())
    print(f"{result['chip']}, {result['memory_bytes'] >> 30} GB, macOS {result['macos']}")
    print(f"{result['model']}, {result['rounds']} rounds, {result['utc'][:10]}\n")
    for name, setup in result["setups"].items():
        print(f"- {name}: `{setup}`")
    for test, details in result["tests"].items():
        print(f"\n## {test}: up to {details['limit']} tokens per reply")
        found = gather(result, test)
        for done in result["runs"]:
            if done["test"] == test and "error" in done:
                print(f"\n{done['setup']} failed in round {done['round']}: {done['error'][:200]}")
        if found:
            show_speeds(details, found)
        llama = {name for name, setup in result["setups"].items() if runs_llama(setup)}
        ours = {name: places for name, places in found.items() if name not in llama}
        others = {name: places for name, places in found.items() if name in llama}
        if ours and others:
            show_ratios(ours, others)
        if found:
            show_work(found)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    modes = parser.add_subparsers(required=True, dest="mode")
    runs = modes.add_parser("run", help="time every setup and write the result")
    runs.add_argument("--model", type=Path, required=True)
    runs.add_argument("--out", type=Path, required=True)
    runs.add_argument("--rounds", type=int, default=3)
    runs.add_argument("--tests", nargs="+", choices=TESTS, default=["questions", "documents"])
    runs.add_argument("--setup", action="append", default=[], metavar="NAME='PROGRAM OPTIONS'")
    shows = modes.add_parser("show", help="print a result")
    shows.add_argument("file", type=Path)
    parts = modes.add_parser("splits", help="see how close the choice was where texts part")
    parts.add_argument("file", type=Path)
    parts.add_argument("--model", type=Path, required=True)
    parts.add_argument("--setup", required=True, help="whose texts to look at")
    parts.add_argument("--reference", required=True, help="a llama.cpp setup of the same result")
    parts.add_argument("--test", choices=TESTS, default="questions")
    args = parser.parse_args()
    # Also stop the running server when this program is told to end.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped"))
    {"run": run, "show": show, "splits": splits}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
