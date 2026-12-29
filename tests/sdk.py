"""Optional real-client check. All requests go to a temporary loopback server."""

import argparse
from pathlib import Path
from typing import Literal

import openai
import pydantic
from smoke import ROOT, server


class Place(pydantic.BaseModel):
    name: str = pydantic.Field(max_length=20)
    kind: Literal["city", "country", "river"]
    people: int | None
    tags: list[str] = pydantic.Field(max_length=2)


def check(exe):
    with (
        server(exe) as (port, _),
        openai.OpenAI(
            api_key="unused",
            base_url=f"http://127.0.0.1:{port}/v1",
            max_retries=0,
            http_client=openai.DefaultHttpxClient(trust_env=False),
        ) as client,
    ):
        model = client.models.list().data[0].id
        assert model == "blood-runner"
        params = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": "What is the capital of Brazil? Reply with just its name.",
                }
            ],
            "max_completion_tokens": 14,
            "temperature": 0,
        }
        reply = client.chat.completions.create(**params)
        with client.chat.completions.create(
            **params, stream=True, stream_options={"include_usage": True}
        ) as events:
            chunks = list(events)
        visible = "".join(c.delta.content or "" for row in chunks for c in row.choices)
        assert visible and reply.choices[0].message.content == visible
        # The second request goes on from what the first one left.
        first, again = reply.usage, chunks[-1].usage
        assert first and again and first.total_tokens == again.total_tokens
        assert first.prompt_tokens_details.cached_tokens == 0
        assert again.prompt_tokens_details.cached_tokens > 0
        print(
            f"OpenAI SDK {openai.__version__} matched {len(chunks)} events and usage for {visible!r}"
        )
        params = {
            "model": model,
            "messages": [{"role": "user", "content": "Describe Recife as JSON."}],
            "response_format": Place,
        }
        place = client.chat.completions.parse(**params).choices[0].message.parsed
        with client.chat.completions.stream(**params) as events:
            streamed = events.get_final_completion().choices[0].message.parsed
        assert isinstance(place, Place) and place == streamed
        print(f"Parsed {place!r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, default=ROOT / "blood-runner")
    parser.add_argument("--model")
    parser.add_argument("--metal", action="store_true")
    args = parser.parse_args()
    exe = [args.bin.resolve()]
    if args.model:
        exe += ["--model", args.model]
    if args.metal:
        exe.append("--metal")
    check(exe)
