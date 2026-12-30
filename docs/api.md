# API reference

The server follows [OpenAI's API](https://platform.openai.com/docs/api-reference). Every request has to contain the whole conversation. As long as the server remembers the start of it, the model [does not read that part again](server.md#several-conversations). [Connect an app](server.md) shows how to start the server.

## Endpoints

| Endpoint | What it does |
| --- | --- |
| `POST /v1/chat/completions` | Writes a reply |
| `POST /v1/responses` | Writes a reply for clients of the [Responses API](#responses-api), OpenAI's newer interface |
| `GET /v1/models` | Lists the names of the model, and gives the size of the context in `limit.context` |
| `GET /health` | Returns `{"status":"ok"}` |

The last two also answer while a reply runs, unless more than 200 requests wait. The server has none of OpenAI's other endpoints, such as `/v1/completions` and `/v1/embeddings`.

## Messages

`messages` holds the conversation. The roles are `system` (or `developer`), `user`, `assistant` and `tool`. The content is a text or a list of texts. Messages from the user and results of tools can also have [pictures](pictures.md).

If the last message is from the assistant, the reply continues that message and has only the new text. The model does not think then. Under a [schema](json.md), that message has to be the start of a value that fits the schema.

The server continues from the last point of the conversation that it still knows. For a follow-up question, the model therefore reads little more than what is new. Qwen3 and Qwen3.5 also read their last reply again. `usage.prompt_tokens_details.cached_tokens` shows how many tokens the model did not read again.

## Settings

| Field | What it does | Default |
| --- | --- | --- |
| `model` | Names the model: `blood-runner`, or one of the names from `--alias` | the first name |
| `stream` | Sends the reply in pieces while the model writes it | `false` |
| `stream_options.include_usage` | Adds a last piece with the numbers of tokens | `false` |
| `max_tokens` or `max_completion_tokens` | Limits the reply to this many tokens, with its thoughts | the rest of the context |
| `temperature` | Sets how random the choices are, from 0 for the most likely token up to 5 | 0 |
| `top_k` | Chooses among this many of the most likely tokens. 0 and numbers above 256 mean 256 | 40 |
| `top_p` | Of these, keeps the most likely ones until their chances add up to this value, 0 to 1 | 1 |
| `min_p` | Drops tokens with less than this fraction of the most likely token's chance, 0 to 1 | 0 |
| `presence_penalty` | Above 0, lowers the chance of tokens that are already in the reply. Below 0, raises it. -2 to 2 | 0 |
| `frequency_penalty` | Does the same, but once for each time that the token is in the reply. -2 to 2 | 0 |
| `repetition_penalty` | Above 1, lowers the chance of tokens that are in the prompt or the reply, 0.1 to 2 | 1 |
| `seed` | Repeats the same random choices | different each time |
| `stop` | Ends the reply before the first of these stop sequences that comes. One text or a list, 64 KiB together | none |
| `response_format` | Sets the form of the reply: `json_schema` or `json_object` for [JSON](json.md), or `text` | `text` |
| `tools`, `tool_choice`, `parallel_tool_calls` | Offer [tools](tools.md) to the model and limit its calls | no tools, `auto`, `true` |
| `reasoning_effort` and others | Set how much the model [thinks](thinking.md#in-a-request) | no thinking |
| `cache_prompt` | `false` makes the model read the whole conversation again | `true` |

[Options](command-line.md#all-options) at the start of the server, such as `--temperature`, replace these defaults. When the model thinks, some settings have [other defaults](thinking.md#random-choices).

With OpenAI, the default for `temperature` is 1. Here it is 0, so the same conversation usually gets the same reply, also after a click on "Regenerate". If you want replies to differ, set a temperature.

**Ignored fields.** These only matter to OpenAI's own service and change nothing: `user`, `metadata`, `store`, `service_tier`, `prompt_cache_key`, `prompt_cache_retention`, `safety_identifier` and `prediction`.

**Other fields.** The server refuses every other field with status 400 and a message such as `unsupported request field 'logit_bias'`. This includes `logprobs`, `logit_bias` and `verbosity`. A field that is off does no harm, which means `null`, `false`, 0 or empty.

`n` can only be 1. The server also refuses audio, and pictures at web addresses.

## Replies

A reply has one entry in `choices`. Its `finish_reason` says why it ended:

| `finish_reason` | Why |
| --- | --- |
| `stop` | The model was done, or one of the texts in `stop` came |
| `length` | The limit of the reply or the end of the context came first |
| `tool_calls` | The model wants to call [tools](tools.md) |

With `"stream": true`, the reply comes as server-sent events. The text is in `delta.content`. Thoughts come before it in `delta.reasoning_content`. Calls of tools are in `delta.tool_calls`, first the name and then the arguments piece by piece. The last line is `data: [DONE]`.

## Responses API

`POST /v1/responses` takes the same messages, pictures, tools and settings. Some of them have another name or form:

| In Chat Completions | In the Responses API |
| --- | --- |
| `messages` | `input`, and `instructions` for the system message |
| `max_tokens` | `max_output_tokens` |
| `reasoning_effort` | `reasoning.effort` |
| `response_format` | `text.format` |
| `{"type": "function", "function": {"name": …}}` in `tools` | `{"type": "function", "name": …}` |

- **Conversation.** The server keeps no replies for later requests, so here, too, send the whole conversation every time. A request with `previous_response_id`, `conversation` or an `item_reference` is refused. With Vercel's AI SDK, `providerOptions: { openai: { store: false } }` avoids that.
- **Reply.** A reply has the list `output` instead of `choices`. Its `status` is `completed`, or `incomplete` if a limit ended it. A stream ends with the event `response.completed`, `response.incomplete` or `response.failed`, without `[DONE]`.
- **Thoughts.** They come as items of the type `reasoning`, in the field `content`. If the request asks for a summary, the same thoughts are in the field `summary` instead, and they are not shortened.
- **Tools.** They can come in groups (`namespace`) or take free text instead of JSON (`custom`). If such a tool has a grammar, the model reads it, but the server does not enforce it. The server leaves out `web_search`. It refuses OpenAI's other built-in tools, also those that run on your computer, such as `apply_patch` and `local_shell`.
- **Other fields.** The server also accepts `truncation`, `include`, `client_metadata`, `prompt_cache_options` and `text.verbosity` here. They do not change what the model writes. It refuses `prediction`.

## Errors

An error has the form that OpenAI's clients expect:

```json
{"error": {"type": "invalid_request_error", "code": null, "message": "use model 'blood-runner'"}}
```

| Status | When |
| --- | --- |
| 400 | Something in the request is wrong or not supported. The message says what |
| 400 with the code `context_length_exceeded` | The conversation does not fit into the context. The message says how many tokens it has. `"truncation": "auto"` does not change that |
| 403 | The request comes from a web page that is not at `localhost` or `127.0.0.1`, such as a site on the web or a page that you opened as a file. Or its address names this Mac in another way than `localhost`, `127.0.0.1` or a name that containers use, such as `host.docker.internal` |
| 404 | The endpoint does not exist here |
| 408 | The request took more than 10 seconds to arrive, or its client was silent for 2 seconds while others waited |
| 413 | The request is larger than 256 MiB |
| 415 | The `Content-Type` is not `application/json` |
| 431 | The header of the request is larger than 16 KiB |
| 500 | An error ended the reply. If it was streamed, an event with the `error` comes instead |

When a client disconnects or closes its sending side, the server drops its request. If the model is reading the prompt at that moment, it reads the prompt to the end first.
