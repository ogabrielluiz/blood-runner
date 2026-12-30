# Tools

An app can offer tools to the model, for example to look something up. A tool is a function of the app, so this is also called function calling. All [four models](models.md) were trained to call them. With the [server](server.md) running, try this:

```sh
curl http://127.0.0.1:8181/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Do I need an umbrella in Recife today?"}],
  "tools": [{"type": "function", "function": {
    "name": "get_weather",
    "description": "Get the weather of a city today",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
  }}]
}'
```

If the model wants to call a function, the reply has `tool_calls`, and its `finish_reason` is `tool_calls`. The app then does this:

1. It runs the function.
2. It adds the model's message to the conversation, and after it a message with the role `tool` that has the result and the `tool_call_id` of the call.
3. It sends the whole conversation again, with the same `tools`.

Agent libraries do this for you.

The model decides what it calls and with which values, and it can be wrong. If a function can do harm, let a person confirm the call first.

## Choose when the model calls a function

| Field | What it does |
| --- | --- |
| `"tool_choice": "auto"` | Lets the model decide. This is the default |
| `"tool_choice": "none"` | Allows no calls |
| `"tool_choice": "required"` | Requires at least one call |
| `"tool_choice": {"type": "function", "function": {"name": "get_weather"}}` | Requires a call of this function |
| `"parallel_tool_calls": false` | Allows no more than one call in a reply |

## What is certain about a call

A finished call always names one of the functions that you offered, and its arguments are always valid JSON. They follow all rules of the function's schema that Blood Runner [can enforce](json.md#which-rules-hold).

It leaves out the rules that it [cannot enforce](json.md#which-schemas-are-refused), such as `uniqueItems` or a `pattern` with look-ahead, so check those yourself. If the function has `"strict": true`, Blood Runner refuses the request instead.

If the `finish_reason` is `length`, a limit ended the reply, and the last call can be incomplete.

## Tools and a schema for the answer

A request can have both. The model then calls a function or answers in JSON. [Replies in JSON](json.md#together-with-tools) has the details.
