"""Optional offline comparison. This module is never loaded by the runner."""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
ROOT = Path(__file__).resolve().parent.parent

TOKEN_CASES = [
    "Hello",
    " I can't believe it's déjà vu! 1234567 $39.99\n",
    'printf("Hello, world!\\n");\n',
    "a" * 511,
    "Zé, açúcar, café, São Paulo",
    "cafe\u0301 com ac\u0327u\u0301car",
    "🩸🦙 世界 你好 한글 👨‍👩‍👧‍👦",
    "\t \n  \n\n    abc   def ",
    "a    b / -1+2==3",
    "   \t\tzz123   ",
    "it's O'REILLY I'M I'd isn't I'LL",
    "def f(x):\n    return x * 3\n",
    "<|im_start|>assistant\nHello<|im_end|>\n",
    "السَّلَامُ عَلَيْكُمْ",
    "English中文mixed→x²⁶³",
    "bad>?####\n\n\t*& $/   \\ {}123",
    "Olá do Brasil! " * 128,
]

CAP = 24
MESSAGES = [
    "What is the capital of Brazil?",
    "Qual é a capital do Brasil? Responda só com o nome da cidade.",
    "Remember that my name is Clara. Reply with just OK.",
    "What is my name?",
    "The secret word is mango. "
    + "Read the next sentence. " * 24
    + "Reply with only the secret word.",
    "Return the Python expression for the squares of the numbers 1 through 5.",
]


# The most tokens that a picture may take in the comparison.
PICTURE_TOKENS = 1024


def command(args, text=None):
    result = subprocess.run(
        [str(arg) for arg in args],
        input=text,
        text=True,
        capture_output=True,
        check=False,
        timeout=120,
    )
    if result.returncode:
        raise RuntimeError(
            f"{args[0]} exited {result.returncode}\n{result.stderr[-900:]}"
        )
    return result.stdout


def first_difference(actual, expected):
    for i, (a, b) in enumerate(zip(actual, expected)):
        if a != b:
            return f"position {i}: {a!r} vs {b!r}"
    return f"length {len(actual)} vs {len(expected)}"


def equal(name, actual, expected):
    if actual != expected:
        raise AssertionError(f"{name} differs at {first_difference(actual, expected)}")


def hf_reference(exe, model_path, metal=False, incremental=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    args = [exe, "--model", model_path, *(["--metal"] if metal else [])]
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=False
    )
    stop_ids = {
        tokenizer.convert_tokens_to_ids(s) for s in ("<|endoftext|>", "<|im_end|>")
    }
    for i, prompt in enumerate(TOKEN_CASES):
        actual = json.loads(command([*args, "--tokenize", "--stdin"], prompt))
        equal(
            f"tokenizer case {i}",
            actual,
            tokenizer.encode(prompt, add_special_tokens=False),
        )
    print(f"{len(TOKEN_CASES)} tokenizer cases matched", flush=True)

    lines = []
    for i, prompt in enumerate(MESSAGES):
        if i != 3:
            lines.append("/reset")
        lines.append(prompt)
    output = command([*args, "--chat", "--json", "-n", CAP], "\n".join(lines) + "\n")
    turns = [json.loads(line) for line in output.splitlines()]
    assert len(turns) == len(MESSAGES)
    assert len(turns[4]["input_ids"]) > 2 * 64
    raw = json.loads(command([*args, "--raw", "--json", "-n", CAP, "Hello"]))
    torch.set_num_threads(1)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.float32,
        attn_implementation="eager",
        local_files_only=True,
        trust_remote_code=False,
    ).eval()
    total = 0
    with torch.inference_mode():
        for i, turn in enumerate([*turns, raw]):
            if i == len(turns):
                ids = tokenizer.encode("Hello", add_special_tokens=False)
            else:
                if i != 3:
                    history = []
                    cached = []
                history.append({"role": "user", "content": MESSAGES[i]})
                rendered = tokenizer.apply_chat_template(
                    history,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                ids = tokenizer.encode(rendered, add_special_tokens=False)
            if i == len(turns):
                cached = []
            prefix = turn["cached_tokens"]
            assert 0 <= prefix <= len(cached)
            assert (prefix > 0) == (i == 3)
            equal(f"turn {i} prompt", cached[:prefix] + turn["input_ids"], ids)
            if incremental:
                tokens = []
                stop = None
                past = None
                context = torch.tensor([ids])
                for _ in range(CAP):
                    result = model(
                        input_ids=context,
                        past_key_values=past,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    past = result.past_key_values
                    sample = int(result.logits[0, -1].argmax())
                    if sample in stop_ids:
                        stop = sample
                        break
                    tokens.append(sample)
                    context = torch.tensor([[sample]])
            else:
                # The causal mask makes the logits at each position a check
                # of the NEXT token given only the preceding prefix. Include
                # a decision for EOS even when the visible reply is empty.
                candidate = turn["output_ids"]
                count = len(candidate) + int(turn["stop_id"] is not None)
                assert count == CAP or (
                    0 < count <= CAP and turn["stop_id"] in stop_ids
                )
                context = torch.tensor([ids + candidate[: count - 1]])
                result = model(input_ids=context, use_cache=False, logits_to_keep=count)
                choices = result.logits[0].argmax(-1).tolist()
                stop = choices[-1] if choices[-1] in stop_ids else None
                tokens = choices[:-1] if stop is not None else choices
                assert not stop_ids.intersection(tokens)
            equal(f"turn {i} completion", turn["output_ids"], tokens)
            assert turn["stop_id"] == stop
            decoded = tokenizer.decode(tokens, clean_up_tokenization_spaces=False)
            assert turn["text"] == decoded
            cached = ids + (tokens if stop is not None else tokens[:-1])
            history.append({"role": "assistant", "content": decoded})
            total += len(tokens) + int(stop is not None)
            print(
                f"HF turn {i} matched {len(ids)} input and {len(tokens)} visible tokens",
                flush=True,
            )
    print(
        f"Matched {total} greedy decisions including stops on {len(turns) + 1} requests"
    )


def draw_pictures(folder):
    """One picture keeps its size, one is made smaller and one larger."""
    from PIL import Image, ImageDraw

    shapes = Image.new("RGB", (416, 288), "white")
    pen = ImageDraw.Draw(shapes)
    pen.rectangle((20, 30, 150, 140), fill="red")
    pen.ellipse((230, 20, 390, 180), fill="blue")
    pen.text((30, 200), "Blood Runner 42", fill="black", font_size=48)

    ramp = Image.linear_gradient("L").resize((1900, 1100))
    sky = Image.merge("RGB", (ramp, ramp.rotate(180), Image.new("L", ramp.size, 200)))
    ImageDraw.Draw(sky).ellipse((1300, 150, 1650, 500), fill="yellow")

    sign = Image.new("RGB", (150, 61), "darkgreen")
    ImageDraw.Draw(sign).text((12, 4), "EXIT", fill="white", font_size=46)

    paths = {}
    for name, picture in (("shapes", shapes), ("sky", sky), ("sign", sign)):
        paths[name] = Path(folder) / f"{name}.png"
        picture.save(paths[name])
    return paths


def fit_picture(processor, path):
    """Resize with Pillow, as Qwen's first processor and the runner do.

    Transformers now uses torchvision. It rounds a few pixels differently, which
    is enough to change a reply where two tokens are almost equally likely.
    """
    from PIL import Image

    picture = Image.open(path).convert("RGB")
    fitted = processor.image_processor(images=[picture], return_tensors="pt")
    _, rows, cols = fitted["image_grid_thw"][0].tolist()
    return picture.resize((16 * cols, 16 * rows), Image.Resampling.BICUBIC)


def picture_reference(exe, model_path, photos):
    """The same comparison for messages with pictures."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    with tempfile.TemporaryDirectory() as folder:
        drawn = draw_pictures(folder)
        talks = [
            [
                (["shapes"], "Which shapes and which text do you see?"),
                ([], "What color is the circle?"),
                (["sign"], "And what does this sign say?"),
            ],
            [(["sky"], "Describe this picture in one sentence.")],
            [(["sign", "shapes"], "What is different between these two pictures?")],
            *([([photo], "Describe this picture.")] for photo in photos),
        ]
        lines = []
        for talk in talks:
            lines.append("/reset")
            for pictures, text in talk:
                lines += [f"/image {drawn.get(name, name)}" for name in pictures]
                lines.append(text)
        limits = ("--ctx", 8192, "--image-tokens", PICTURE_TOKENS)
        output = command(
            [exe, "--model", model_path, "--metal", *limits]
            + ["--chat", "--json", "-n", CAP],
            "\n".join(lines) + "\n",
        )
        turns = [json.loads(line) for line in output.splitlines()]
        assert len(turns) == sum(map(len, talks))

        processor = AutoProcessor.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False
        )
        processor.image_processor.size = {
            "shortest_edge": 64 * 32 * 32,
            "longest_edge": PICTURE_TOKENS * 32 * 32,
        }
        model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            dtype=torch.float32,
            attn_implementation="eager",
            local_files_only=True,
            trust_remote_code=False,
        ).eval()
        tokenizer = processor.tokenizer
        stop_ids = {
            tokenizer.convert_tokens_to_ids(s) for s in ("<|endoftext|>", "<|im_end|>")
        }
        total = 0
        for talk in talks:
            history, cached = [], []
            for pictures, text in talk:
                turn = turns.pop(0)
                shown = [
                    {
                        "type": "image",
                        "image": fit_picture(processor, drawn.get(name, name)),
                    }
                    for name in pictures
                ]
                history.append(
                    {
                        "role": "user",
                        "content": [*shown, {"type": "text", "text": text}],
                    }
                )
                inputs = processor.apply_chat_template(
                    history,
                    add_generation_prompt=True,
                    enable_thinking=False,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                )
                ids = inputs["input_ids"][0].tolist()
                prefix = turn["cached_tokens"]
                assert (prefix > 0) == (len(history) > 1)
                equal("prompt", cached[:prefix] + turn["input_ids"], ids)
                reply = turn["output_ids"]
                stop = turn["stop_id"]
                count = len(reply) + int(stop is not None)
                assert count == CAP or stop in stop_ids
                # Pictures come before the reply, so it only adds plain text.
                extra = torch.tensor([reply[: count - 1]], dtype=torch.long)
                for name, value in (
                    ("input_ids", extra),
                    ("attention_mask", torch.ones_like(extra)),
                    ("mm_token_type_ids", torch.zeros_like(extra)),
                ):
                    inputs[name] = torch.cat((inputs[name], value), 1)
                with torch.inference_mode():
                    logits = model(**inputs, use_cache=False, logits_to_keep=count)
                choices = logits.logits[0].argmax(-1).tolist()
                equal("reply", reply + [stop] * (stop is not None), choices)
                cached = ids + (reply if stop is not None else reply[:-1])
                history.append(
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": turn["text"]}],
                    }
                )
                total += count
                print(
                    f"Matched {len(ids)} input tokens and {turn['text']!r}", flush=True
                )
    print(f"Matched {total} greedy decisions about pictures")


def gguf_reference(exe, model, runtime, metal=False):
    args = [exe, "--model", model, *(["--metal"] if metal else [])]
    common = ["--offline", "-m", model, "--no-escape"]
    prompts = [
        ("The capital of Brazil is", True, 12),
        ("Qual é a capital do Brasil?", False, 24),
        ("What is 2 + 2? Reply with only the number.", False, 12),
    ]
    for prompt, raw, cap in prompts:
        payload = (
            prompt
            if raw
            else (
                f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
        )
        expected = json.loads(
            command([runtime / "llama-tokenize", *common, "--ids", "--stdin"], payload)
        )
        actual = json.loads(
            command([*args, "--json", "-n", cap, *(["--raw"] if raw else []), prompt])
        )
        equal("input tokens", actual["input_ids"], expected)
        reference = command(
            [
                runtime / "llama-completion",
                *common,
                "-no-cnv",
                "--no-display-prompt",
                "--no-warmup",
                "-ngl",
                0,
                "-t",
                4,
                "--temp",
                0,
                "-c",
                512,
                "-n",
                cap,
                "-p",
                payload,
            ]
        )
        # llama-completion prints its own terminator and two trailing newlines.
        text = reference.removesuffix("\n\n").removesuffix(" [end of text]\n")
        equal("GGUF text", actual["text"], text)
        print(
            f"GGUF matched {len(expected)} input IDs and {len(text)} output characters"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metal", action="store_true", help="test GPU inference")
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="also exercise the Transformers KV cache by generating step by step",
    )
    parser.add_argument("--bin", type=Path, default=ROOT / "blood-runner")
    parser.add_argument(
        "--hf", type=Path, help="local Qwen2.5-0.5B-Instruct or Qwen3.5-0.8B snapshot"
    )
    parser.add_argument(
        "--pictures",
        action="store_true",
        help="compare replies about pictures, with Qwen3.5 and --metal",
    )
    parser.add_argument(
        "--photo", type=Path, action="append", default=[], help="one more picture"
    )
    parser.add_argument(
        "--gguf", type=Path, help="local Unsloth Qwen3-0.6B-Q4_K_M.gguf"
    )
    parser.add_argument(
        "--llama", type=Path, help="directory containing llama.cpp b12676 tools"
    )
    a = parser.parse_args()
    if not a.hf and not a.gguf:
        parser.error("pass --hf and/or --gguf")
    if a.gguf and not a.llama:
        parser.error("--gguf requires --llama")
    if a.pictures and not (a.hf and a.metal):
        parser.error("--pictures requires --hf and --metal")
    if a.pictures:
        photos = [photo.resolve() for photo in a.photo]
        picture_reference(a.bin.resolve(), a.hf.resolve(), photos)
    elif a.hf:
        hf_reference(a.bin.resolve(), a.hf.resolve(), a.metal, a.incremental)
    if a.gguf:
        gguf_reference(a.bin.resolve(), a.gguf.resolve(), a.llama.resolve(), a.metal)
