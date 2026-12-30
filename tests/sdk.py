"""Optional real-client check. All requests go to a temporary loopback server."""

import argparse
from pathlib import Path
from typing import Literal

import openai
import pydantic
from program import BLIND, COLORS, ROOT, colors_in, png, server, show


class Place(pydantic.BaseModel):
    name: str = pydantic.Field(max_length=20)
    kind: Literal["city", "country", "river"]
    people: int | None
    tags: list[str] = pydantic.Field(max_length=2)


class LookUpWeather(pydantic.BaseModel):
    """Look up the weather of a city."""

    city: str = pydantic.Field(max_length=20)
    unit: Literal["celsius", "fahrenheit"]


def ask(content):
    return [{"role": "user", "content": content}]


def check_text(chat, model):
    params = {
        "model": model,
        "messages": ask("What is the capital of Brazil? Reply with just its name."),
        "max_completion_tokens": 14,
        "temperature": 0,
    }
    reply = chat.create(**params)
    with chat.create(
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
    print(f"Matched {len(chunks)} events and usage for {visible!r}")
    end = visible[2:5]
    choice = chat.create(**params, stop=end).choices[0]
    assert choice.finish_reason == "stop"
    assert choice.message.content == visible[: visible.index(end)]
    print(f"Stopped before {end!r}")


def check_format(chat, model):
    params = {
        "model": model,
        "messages": ask("Describe Recife as JSON."),
        "response_format": Place,
    }
    place = chat.parse(**params).choices[0].message.parsed
    with chat.stream(**params) as events:
        streamed = events.get_final_completion().choices[0].message.parsed
    assert isinstance(place, Place) and place == streamed
    print(f"Parsed {place!r}")


def check_tools(chat, model):
    messages = ask("What is the weather in Recife?")
    params = {
        "model": model,
        "tools": [openai.pydantic_function_tool(LookUpWeather)],
        "tool_choice": "required",
        "parallel_tool_calls": False,
    }
    message = chat.parse(messages=messages, **params).choices[0].message
    with chat.stream(messages=messages, **params) as events:
        streamed = events.get_final_completion().choices[0].message
    (call,), (again,) = message.tool_calls, streamed.tool_calls
    wanted = call.function.parsed_arguments
    assert isinstance(wanted, LookUpWeather)
    assert again.function.parsed_arguments == wanted
    result = {"role": "tool", "tool_call_id": call.id, "content": "31 degrees, sun"}
    params |= {"tool_choice": "none", "max_completion_tokens": 40}
    reply = chat.create(messages=[*messages, message, result], **params).choices[0]
    assert reply.message.content and not reply.message.tool_calls
    print(f"Called {wanted!r} and read its result: {reply.message.content!r}")
    # The library reads every text of the model as the answer, even beside a call.
    say = "Say in one sentence what you are going to do before you do it."
    rules = {"role": "system", "content": say}
    params |= {"tool_choice": "auto", "max_completion_tokens": 600}
    params |= {"messages": [rules, *messages], "response_format": Place}
    message = chat.parse(**params).choices[0].message
    with chat.stream(**params) as events:
        streamed = events.get_final_completion().choices[0].message
    assert isinstance(message.parsed, Place) or message.tool_calls
    assert message.parsed == streamed.parsed
    print(f"Chose {message.parsed or message.tool_calls[0].function!r}")


def check_thinking(chat, model):
    messages = ask("Is 91 a prime number?")
    params = {
        "model": model,
        "messages": messages,
        "reasoning_effort": "high",
        "max_completion_tokens": 400,
        "seed": 1,
    }
    message = chat.create(**params).choices[0].message
    thoughts = getattr(message, "reasoning_content", None)
    if thoughts is None:
        print("This model does not think")
        return
    with chat.create(**params, stream=True) as events:
        deltas = [c.delta for row in events for c in row.choices]
    again = "".join(getattr(d, "reasoning_content", None) or "" for d in deltas)
    assert thoughts and thoughts == again
    assert message.content == "".join(d.content or "" for d in deltas)
    # The client sends the thoughts back as it got them.
    params["messages"] = [*messages, message, *ask("Are you sure?")]
    assert chat.create(**params).usage.prompt_tokens_details.cached_tokens > 0
    print(f"Thought {len(thoughts)} characters before {message.content[:40]!r}")


def check_pictures(chat, model):
    question = {"type": "text", "text": "What color is this? Reply with one word."}

    def look(color):
        messages = ask([show(png(64, 64, color * 4096)), question])
        reply = chat.create(model=model, messages=messages, max_completion_tokens=8)
        return reply.choices[0].message.content

    try:
        look(COLORS["red"])
    except openai.BadRequestError as error:
        reason = error.body["message"]
        assert reason.startswith(BLIND), reason
        print(f"No pictures: {reason}")
        return
    for name, color in COLORS.items():
        said = look(color)
        assert colors_in(said) == [name], (name, said)
    print(f"Saw {', '.join(COLORS)}")


def check_items(responses, model):
    """The newer interface, which the library's own agents use."""
    params = {"model": model, "input": "What is the capital of Brazil?"}
    reply = responses.create(**params)
    with responses.stream(**params) as events:
        kinds = [event.type for event in events]
        streamed = events.get_final_response()
    assert reply.status == streamed.status == "completed"
    assert reply.output_text and reply.output_text == streamed.output_text
    assert streamed.usage.input_tokens_details.cached_tokens > 0
    print(f"Followed {len(kinds)} events to {reply.output_text!r}")

    params["input"] = "Describe Recife as JSON."
    place = responses.parse(**params, text_format=Place).output_parsed
    with responses.stream(**params, text_format=Place) as events:
        again = events.get_final_response().output_parsed
    assert isinstance(place, Place) and place == again

    items = ask("What is the weather in Recife?")
    tool = openai.pydantic_function_tool(LookUpWeather)
    params |= {"tools": [tool]}
    one = {"tool_choice": "required", "parallel_tool_calls": False}
    (call,) = responses.parse(**params | one | {"input": items}).output
    with responses.stream(**params | one | {"input": items}) as events:
        (same,) = events.get_final_response().output
    wanted = call.parsed_arguments
    assert isinstance(wanted, LookUpWeather) and same.parsed_arguments == wanted
    result = {"call_id": call.call_id, "output": "31 degrees, sun"}
    items += [call, result | {"type": "function_call_output"}]
    either = params | {"input": items[:1], "text_format": Place}
    either |= {"instructions": "Say what you are going to do before you do it."}
    chosen = responses.parse(**either)
    kinds = [item.type for item in chosen.output if item.type != "reasoning"]
    assert isinstance(chosen.output_parsed, Place) or {*kinds} == {"function_call"}
    # Here the library does not bring a tool into the form of this interface.
    params["tools"] = [{"type": "function"} | tool["function"]]
    params |= {"tool_choice": "none", "max_output_tokens": 40}
    said = responses.create(**params | {"input": items}).output_text
    assert said
    print(f"Called {wanted!r} and read its result: {said!r}")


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
        print(f"OpenAI SDK {openai.__version__}")
        model = client.models.list().data[0].id
        assert model == "blood-runner"
        parts = check_text, check_format, check_tools, check_thinking, check_pictures
        for part in parts:
            part(client.chat.completions, model)
        check_items(client.responses, model)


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
