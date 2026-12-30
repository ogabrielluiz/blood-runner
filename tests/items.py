"""Check /v1/responses, where a conversation is a list of items."""

import contextlib
import json

from program import CAP, QUESTION, TOOL, check_place, connect, request

# The newer of the two places to ask for a reply.
NEWER = "/v1/responses"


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
