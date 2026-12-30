# Thinking

Qwen4, Qwen3.5 and Qwen3 can think before they answer. That helps with hard questions and takes longer. They only do it when you ask for it:

```sh
./blood-runner --model qwen4 --metal --ctx 32768 --think high "Is 2027 a prime number?"
```

The thoughts go to stderr and the answer to stdout. With `--json` or `--batch`, the thoughts are in the field `thinking` instead.

Qwen4 knows the levels `low`, `high` and `xhigh`. With Qwen3.5 and Qwen3, each of these turns thinking on and there is no difference between them. Qwen2.5 cannot think, and if you ask it to, the program ends with a message.

## In a request

The level after `--think` applies to every request to the [server](server.md) that does not set its own. A request sets one like this:

```sh
curl http://127.0.0.1:8181/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is 17 * 23?"}],
  "reasoning_effort": "low"
}'
```

| Field | What it does |
| --- | --- |
| `reasoning_effort` | Sets how much the model thinks, with a word from the next table |
| `enable_thinking` | Turns thinking on or off, for apps that know no levels. `true` means the level after `--think`, or `high` if there is none |
| `thinking_budget` | Limits the thoughts to this many tokens. The names `thinking_token_budget`, `thinking_budget_tokens` and `reasoning_budget_tokens` do the same |
| `preserve_thinking` | With `false`, Qwen4 does not see its thoughts about earlier questions |

| `reasoning_effort` | Level |
| --- | --- |
| `none` or `off` | no thinking |
| `minimal` or `low` | `low` |
| `medium` or `high` | `high` |
| `xhigh`, `max` or `ultra` | `xhigh` |

The fields can also be inside `chat_template_kwargs`. If one of them turns thinking off, the model does not think. A budget of 0 also turns it off. A budget above 0 does not turn it on.

Some apps set `reasoning_effort` in every request, and then the model thinks every time.

Qwen2.5 refuses `"enable_thinking": true` and ignores `reasoning_effort` and `thinking_budget`.

## In a reply

The thoughts come before the answer, in the field `reasoning_content`. `usage.completion_tokens_details.reasoning_tokens` counts them. A [schema](json.md), `stop` and `tool_choice` only apply to the answer.

If the app sends the thoughts back with the conversation, the model reads them as it was trained to. Qwen4 reads all of them. Qwen3.5 and Qwen3 only read those since the last question.

## How long a model thinks

The model decides how long it thinks, within limits:

- The thoughts can have up to 32,768 tokens, or as many as `thinking_budget` says.
- Blood Runner keeps room for the answer. This is half of the tokens that the context and the limit of the reply still allow, but no more than 8,192.

When the thoughts reach a limit, Blood Runner ends them with a sentence that Qwen recommends for this, and the model answers. That sentence takes about 20 tokens more. If the whole reply can have fewer than about 300 tokens, the model answers without thinking. With a small `thinking_budget`, it also thinks in shorter replies.

Sometimes a model repeats a word or a few lines without end. Blood Runner usually notices that within a few hundred tokens and ends the thoughts in the same way.

## Random choices

A model that always takes the most likely token may never stop thinking. When a model thinks, Blood Runner therefore uses the settings that Qwen recommends for this:

| Model | `temperature` | `top_p` | `top_k` | `presence_penalty` |
| --- | ---: | ---: | ---: | ---: |
| Qwen4 | 1 | 0.95 | 20 | 0 |
| Qwen3.5 | 1 | 0.95 | 20 | 1.5 |
| Qwen3 | 0.6 | 0.95 | 20 | 0 |

They apply to the whole reply, so the answer differs each time as well, unless you set a `seed`. If you set one of these values yourself, the others stay as in the table.
