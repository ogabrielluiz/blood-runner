# Blood Runner

Blood Runner runs Qwen language models on Macs with Apple Silicon. The largest is Qwen4 35B, a mixture of experts whose files take 33 GB. It runs on a Mac with 24 GB of memory. You can chat in the terminal, send prompts from scripts, or connect [an app](#use-it-from-an-app) or [Codex](#codex) to the local server, which follows OpenAI's API. The models can [think before they answer](#thinking), [look at pictures](#pictures), [call the tools](#tools) that an app offers them, and [reply in JSON](#replies-in-json) that follows a schema.

Tokenizer, model, sampling, JSON schemas and server are written in [Blood](https://github.com/anomalyco/blood), with Metal kernels for the GPU. The program does not use Python or another inference library.

It writes one reply at a time, and [conversations can take turns](#use-it-from-an-app). For several replies at once or other models, use [llama.cpp](https://github.com/ggml-org/llama.cpp).

## Speed

On a Mac mini with M5 Pro and 24 GB, with the same Qwen4 35B file, the same prompts and the same limits:

| | Blood Runner | llama.cpp | llama.cpp, context in 8 bits |
| --- | ---: | ---: | ---: |
| Tokens per second, answers to questions | 99 | 68 | 70 |
| First text of an answer | 0.14 s | 0.16 s | 0.15 s |
| Tokens per second, replies about long texts | 73 | 54 | 55 |
| First text after reading 25,030 tokens | 25.9 s | 40.7 s | 39.5 s |
| First text, one more question about the long text | 0.17 s | 0.16 s | 0.15 s |

llama.cpp was b13792. When the comparison started on 29 December 2026, two newer versions were out, b13793 and b13795. Their [changes](https://github.com/ggml-org/llama.cpp/compare/b13792...b13795) are for NVIDIA cards, for the BitNet model and in scripts that write model files. To find its best setups, 118 were tried with less free memory or with earlier versions, and then 16 with the memory free. Those that were best in one of the measures took part: two with a context in 16 bits, llama.cpp's default, and three with 8 bits, which takes less memory and rounds more. Each column shows the best of its kind in that row, so two rows can come from different setups. Blood Runner kept 32 bits. An older build of Blood Runner had taken part by mistake, so the right one ran its three rounds on its own afterwards ([details](benchmarks/README.md#what-was-the-same)). [The benchmark page](benchmarks/README.md) has all numbers, the replies, and the commands to repeat it.

The whole model needs a little more memory than Metal recommends for the GPU on this Mac. Blood Runner was made for that case. With more memory or with a higher limit for the GPU, the difference may be smaller, or llama.cpp may be faster. That was not measured. With less free memory, beside a virtual machine that held about 4.7 GB of it, Blood Runner answered the questions with 101 tokens per second and llama.cpp with 65. [The page has that test, too](benchmarks/README.md#with-less-free-memory).

Since that comparison, Blood Runner keeps Qwen4's context in [four bits](#qwen4-35b), which leaves more memory for the model. Both versions ran in turns beside a virtual machine, with a context of 32,768 tokens. The new one answered questions with 93 instead of 85 tokens per second, and its first text after reading 24,959 tokens came after 19.8 seconds instead of 25.1. With a context of 65,536 tokens, it reached 91 tokens per second and 19.9 seconds. llama.cpp was not part of that test.

The small Qwen3 0.6B fits with room to spare. There, Blood Runner answered the questions with 471 tokens per second and llama.cpp with 357.

## Start here

You need a Mac with Apple Silicon and the Xcode Command Line Tools (`xcode-select --install`). The build downloads the Blood compiler into this folder, compares it with a known checksum, runs the tests and writes `./blood-runner`. Outside this folder it only leaves the compiler's cache, about 300 MB in `~/.cache/blood`. Three tests run at a time, which takes up to 4 GB of memory and 2 GB on the disk. On a small Mac, `BLOOD_JOBS=1 ./build.sh` runs them one by one. If another program keeps a large model in the GPU's memory, quit it first, or some tests fail.

```sh
git clone https://github.com/ogabrielluiz/blood-runner.git
cd blood-runner
./build.sh
./tools/get-qwen3.sh
./blood-runner --model qwen3 --metal "What is the capital of Brazil?"
./blood-runner --model qwen3 --metal --chat
```

These four models are tested. Another file of the same families may work with `--model PATH`.

| Name | Model | Size | How to get it |
| --- | --- | ---: | --- |
| `qwen4` | Qwen4 35B A3B, [Unsloth UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/b068eeccbecff93347583944ec4d42bca763b8ce/UD-IQ4_XS) | 33 GB | `./tools/get-qwen4.sh` |
| `qwen3.5` | [Qwen3.5 0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) | 1.8 GB | `hf download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17` |
| `qwen3` | Qwen3 0.6B, [Unsloth Q4_K_M](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF) | 397 MB | `./tools/get-qwen3.sh` |
| `qwen2.5` | [Qwen2.5 0.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) | 1 GB | `hf download Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775` |

The `hf` command is [Hugging Face's own](https://huggingface.co/docs/huggingface_hub/guides/cli). `--list-models` shows which of the four are on this Mac. The runner looks for `qwen3` in the folder `models` of the place where you start it, and for the others in your home folder. Without `--model`, it takes the path or name in `BLOOD_MODEL`, or else the first one it finds. `--metal` runs the model on the GPU. The three small ones also run on the CPU without it.

```sh
printf 'Translate to English.\nBom dia!\n' | ./blood-runner --metal --stdin
./blood-runner --metal --system "Answer in Portuguese." --temperature 0.7 --top-k 20 --seed 7 "Explain rain."
./blood-runner --metal --raw --json -n 16 "The capital of Brazil is"
printf 'Reply with OK only.\nWhat is 2 + 2?\n' | ./blood-runner --metal --batch -n 12
./blood-runner --tokenize "Olá, mundo!"
```

- In `--chat`, a line is a message. `/image FILE` shows a picture with the next one, `/reset` forgets the conversation and `/exit` closes it. For a prompt with several lines use `--stdin`. `--batch` answers each line on its own, with one JSON object per line, and skips empty ones. A line that has no reply, for example because it is too long, gives an object with an `error`, and the others go on.
- The most likely token wins by default. `--temperature` turns on random choices. They differ each time, unless you give a `--seed`. `--top-k`, `--top-p` and `--min-p` leave out unlikely tokens, and `--presence-penalty`, `--frequency-penalty` and `--repetition-penalty` can make a model repeat itself less. Qwen recommends `--temperature 0.7 --top-p 0.8 --top-k 20 --presence-penalty 1.5` for Qwen4 without thinking, and `--temperature 1 --top-k 20 --presence-penalty 2` for Qwen3.5.
- A reply can take the rest of the context, or with `--raw` and no schema up to 128 tokens of it. `-n` sets another limit.
- `--stop TEXT` ends a reply before this text. It can be given several times.
- `--stats` writes timings to stderr, and `--json` puts them next to the text and the token IDs. The time to the first token includes reading the prompt, but not loading the model.
- `./blood-runner --help` lists all options.

## Qwen4 35B

This model needs macOS 26 or later and a GPU with Metal 4. `./tools/get-qwen4.sh` puts its files where the runner looks for them, in `~/Models/Qwen4-35B-A3B-UD-IQ4_XS`. The model comes in two files, and the third is its [picture encoder](#pictures). For another place, pass the path of the first file.

```sh
./blood-runner --model qwen4 --metal --chat --ctx 8192
./blood-runner --model qwen4 --metal --stats -n 32 "Qual é a capital do Brasil?"
./blood-runner --model qwen4 --inspect
```

On a Mac with 24 GB, run one model at a time. The context has 2,048 tokens unless you ask for more with `--ctx`, up to 262,144.

How it fits and what makes it fast:

- **Experts in memory.** Each layer has 256 experts, and a token uses eight of them. The runner [keeps the ones used most recently](src/qwen4_experts.blood) in memory that the GPU holds from the start, whatever layer they belong to. With 24 GB there is room for about 8,800 of the 10,240 with a context of 2,048 tokens, 8,600 with 32,768 and 7,600 with 262,144. When a token needs another one, the kernel asks the CPU for it and waits in the middle of its work. That relies on a memory scope that Apple's compiler accepts but does not document. Without it, the runner still works but is slower.
- **Guessed tokens.** The model file has an extra block that [predicts one more token](src/qwen4_draft.blood). The runner computes that guess beside the token that is certain. If the model then chooses the same one, it is done already. A wrong guess costs a little time and never changes the text, at any temperature. `--no-draft` turns guesses off.
- **Long prompts.** A prompt runs [layer by layer](src/qwen4_prompt.blood), up to 4,096 tokens at a time, on the GPU's matrix units. While the GPU works on the experts that are there, the missing ones load. Weights and inputs are rounded to 16-bit floats for the large products of a prompt, as in llama.cpp.
- **Long contexts.** Qwen4 was trained to read its context in [four bits](src/shaders_cache.blood), so the runner keeps it that way. A token takes about 7 KB, and 262,144 tokens take 1.9 GB. After the first 2,000 or so, a token no longer looks at all the others. [An index](src/shaders_qsa.blood) chooses 512 groups of four for it. On a Mac mini with M5 Pro, the first text about a prompt of 60,000 tokens came after 46 seconds, and about one of 249,000 tokens after 3 minutes and 22 seconds. For every later question, it came after 0.1 seconds. In four texts of 60,000 to 249,000 tokens, it found all of the 80 facts that were hidden there.
- **Memory between requests.** While they wait, chat and the server [hold the model in memory](src/idle.blood) for three minutes. After that, macOS can give the memory to other programs. In a test, the first word of the next answer came after 0.3 seconds instead of 0.1, and after 1.4 seconds when another program had used the memory in between.
- **Leaving room.** Experts fill the memory that Metal recommends for the GPU, except for 1 GiB. If your Mac runs short, close other programs, lower `--ctx` or set a limit with `--resident-layers 16`. That means more loading. `--stats` shows how many experts are held and how many had to be loaded. If another program holds the GPU's memory, a request fails and says so.

The file also has a table of 11.5 GB that the model looks things up in. It stays on disk, and only the rows that a token needs are read.

## Thinking

Qwen4, Qwen3.5 and Qwen3 can think before they answer. That helps with hard questions and takes longer. They only do it when you ask for it:

```sh
./blood-runner --model qwen4 --metal --ctx 32768 --think high "In how many ways can five people sit at a round table if two of them do not want to be neighbors?"
```

The thoughts go to stderr and the answer to stdout. Qwen4 knows the levels `low`, `high` and `xhigh`. For the other two, each of these just means that they think.

- With `--serve`, the level counts for requests that name none. A request can choose its own with `reasoning_effort`, where `none` turns thinking off, `minimal` is the same as `low`, `medium` as `high`, and `max` as `xhigh`. `enable_thinking`, alone or in `chat_template_kwargs`, works too. Some apps name an effort in every request, so with them the model thinks every time.
- In a reply, the thoughts have a field of their own, `reasoning_content`, and come before the text. `usage.completion_tokens_details.reasoning_tokens` counts them.
- If the app sends the thoughts back with the conversation, the model sees what it has learned to see: Qwen4 all of them, the other two those since the last question. `"preserve_thinking": false` hides Qwen4's older ones.
- A schema, texts to stop at and `tool_choice` count for the answer and not for the thoughts.
- The model decides how long it thinks. It can take up to 32,768 tokens, or as many as `thinking_budget` in a request says. Half of the room that the context and the output limit leave stays free for the answer, or 8,192 tokens of it. Other servers call the field `thinking_token_budget`, `thinking_budget_tokens` or `reasoning_budget_tokens`, and these names work as well. When the limit is reached, the runner ends the thoughts with a sentence that Qwen proposes for this, and the model answers. With room for less than about 300 tokens, it answers at once.
- Sometimes a model repeats a word or a few lines without end. The runner notices that, as a rule within a few hundred tokens, and ends the thoughts in the same way.
- Where you choose no settings for the random choice, the ones that Qwen recommends for thinking apply: temperature 1, or 0.6 for Qwen3, `top_p` 0.95 and `top_k` 20, and for Qwen3.5 a `presence_penalty` of 1.5.

## Pictures

Qwen4 and Qwen3.5 can look at PNG, JPEG, WebP, GIF and BMP files. This needs `--metal` and macOS 26 or later.

```sh
./blood-runner --model qwen4 --metal --ctx 8192 --image receipt.jpg "What did I buy, and when?"
```

`--image` can be given several times. The pictures come before the first message, or with `--batch` before each one. In `--chat`, type `/image ` and drop a file on the terminal window. [An app](#use-it-from-an-app) sends pictures the way OpenAI's clients do, in messages from the user or in the results of tools:

```sh
{
  printf '{"messages":[{"role":"user","content":[{"type":"text","text":"What is this?"},'
  printf '{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,'
  base64 -i photo.jpg | tr -d '\n'
  printf '"}}]}]}'
} | curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' --data-binary @-
```

- The file has to be in the request. The server loads no web addresses and opens no files for a client.
- A picture takes one token for every 32 × 32 pixels. Very small ones are enlarged first, to about 64 tokens. Large ones are made smaller, so that each takes a quarter of the context at most. With `--ctx 8192` that is 2,048 tokens, enough for about 1,900 × 1,100 pixels. The limit is never below 64 or above 4,096 tokens. For small print, allow more with `--image-tokens`. In a request, `"detail": "low"` allows at most 256, and `auto`, `high` and `original` mean the whole limit.
- The model reads a picture once. It then counts as part of the conversation, and a question about it later is answered as fast as one about a text.
- The runner [reads the weights of the encoder from the file](src/metal_vision.blood) for each new picture and does not keep them, so Qwen4's experts have as much memory as before.
- JPEG photos stand the way the camera was held. Transparent parts become white. Files with more than 50 million pixels are refused, and so are pictures that are more than 200 times as long in one direction as in the other.

## Tools

An app can offer functions to the model, for example to look something up. Every one of the four models has learned to call them. With the server running:

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Do I need an umbrella in Recife today?"}],
  "tools": [{"type": "function", "function": {
    "name": "get_weather",
    "description": "Get the weather of a city today",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
  }}]
}'
```

If the model wants a function, the reply has `tool_calls` and the `finish_reason` `tool_calls`. The app runs the function and sends the whole conversation again, with the model's message and then the result in a message with the role `tool`. Libraries for agents do that by themselves.

- The names and the arguments of a finished call always fit. With the `finish_reason` `length`, a limit ended the reply, and the last call can be incomplete. The runner holds calls to the schema of the function in the same way as [replies in JSON](#replies-in-json). If a schema has a rule that it cannot promise, it leaves that rule out, unless the function has `"strict": true`. Then it refuses the request.
- `tool_choice` can be `auto`, `none`, `required` or one function, as in `{"type": "function", "function": {"name": "get_weather"}}`. `"parallel_tool_calls": false` allows no more than one call in a reply.
- Whether a call makes sense is up to the model. If a function can do harm, let a person confirm it first.

## Replies in JSON

Give the runner a [JSON schema](https://json-schema.org/understanding-json-schema/) and every finished reply is JSON that follows it, at any temperature. On the command line, `--schema FILE` does this for one prompt, `--stdin`, `--batch` and `--chat`. The [server](#use-it-from-an-app) takes the schema from each request, in the form that OpenAI's clients send. With the server running:

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Where is Recife? Give the city, the country and the number of people."}],
  "response_format": {"type": "json_schema", "json_schema": {"name": "place", "schema": {
    "type": "object",
    "properties": {
      "city": {"type": "string"},
      "country": {"type": "string"},
      "people": {"type": ["integer", "null"], "minimum": 1}
    },
    "required": ["city", "country", "people"]
  }}}
}'
```

The runner [reads the reply byte by byte](src/json_guide.blood) and picks among the tokens after which it can still become a value that fits.

- The model reads the schema at the end of the last question, or at the end of the instructions if there is no question. With `--raw` it never sees the schema. With every new question, it reads the schema again. For Qwen4 on the Mac mini, that takes a little less than a second per 1,000 tokens. Clear names and a `description` for a field tell it what belongs there. Every required field gets some value, so allow `null` where there may be nothing to say.
- With [tools](#tools) and a schema in one request, the model can call a function or answer in JSON. It then reads the schema at the end of its instructions, and if the schema changes during a conversation, it reads the conversation again. What it says before a call or the answer counts as a thought, because libraries take all other text for the answer. The small models sometimes call a function over and over instead of answering.
- Fields come in the order of the schema. Optional fields can be missing. If the schema lists `properties`, a reply only has fields that are named there or under `required`, unless `additionalProperties` allows others.
- These rules hold: `type`, `enum`, `const`, `properties`, `required`, `additionalProperties`, `items`, `prefixItems`, `anyOf`, `allOf`, `$ref` within the schema, the limits for lengths, counts and numbers, `multipleOf`, `pattern`, and the formats `date`, `time`, `date-time`, `duration`, `uuid`, `hostname`, `email`, `ipv4` and `ipv6`. Other formats are not checked, and neither is the length of a `hostname`. `oneOf` is read as `anyOf`. `propertyNames` can only list the names.
- A schema with a rule that the runner cannot promise is refused with status 400 and a message that says why. That concerns `not`, `if`, `patternProperties`, `minProperties`, `uniqueItems`, `contains`, `dependentRequired` and their relatives, references to other files, and patterns with word boundaries, back references, look-behind or look-ahead, except `(?!x)` with a single character or class. A schema that takes too much work to read is refused as too large. Keywords that only describe a value change nothing.
- A pattern means what it means in JavaScript with the `u` flag, as far as it is supported. Strings under a `pattern` or `format` have no `\u` escapes. Where the model makes up a number within limits or in steps, it has up to 19 digits before the point, 16 after it and no exponent.
- `{"type": "json_object"}` asks for any object. Every schema counts as strict, even if the request says otherwise.
- The `finish_reason` `stop` says that a reply is whole, unless one of the texts in `stop` cut it short. With `length`, the output limit or the end of the context came first, and the reply can be incomplete. `--json` says `context` for the second.
- Some schemas can lead a reply to a point where nothing fits any more. Then the request fails with status 500 and a message, or with an error event if the reply is streamed. This can happen when a string has a `pattern` or `format` together with a length limit, or more than one of them, because the runner checks each of these rules on its own. It can happen when a pattern asks for a rare character that takes several tokens. It also happens when choices look alike for so long that there are more than 256 ways to read the reply.

## Use it from an app

```sh
./blood-runner --model qwen4 --metal --ctx 32768 --serve 8080
```

Point the app at `http://127.0.0.1:8080/v1` with the model name `blood-runner`. If it insists on a key, any text will do. Many apps send long instructions and dozens of tools with every message, so give the server plenty of context. The first message from Open WebUI or Hermes Agent had about 11,000 tokens, and those from seven other apps between 1,700 and 8,200. Hermes Agent only starts with a context of at least 64,000 tokens, so give it `--ctx 65536`.

To try it from another terminal:

```sh
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"blood-runner","messages":[{"role":"user","content":"What is 2 + 2?"}],"stream":true,"max_tokens":32}'
```

- `POST /v1/chat/completions` takes messages from the system, the user, the assistant and tools. If the last one is from the assistant, the reply goes on from there and has only what is new. Under a schema, that message has to be the start of a value that fits. Send the whole conversation every time. The server goes on from the last point that it still knows, so a follow-up waits for little more than its new part. Qwen3 and Qwen3.5 also read their last reply again. `usage.prompt_tokens_details.cached_tokens` tells how many tokens it did not read again.
- `POST /v1/responses` is the address of OpenAI's newer interface, the Responses API. It takes the same messages, pictures, tools and settings, some of them under other names: `input`, `instructions`, `max_output_tokens`, `reasoning.effort` and `text.format`. Thoughts come as items of the type `reasoning`, or as their summary if the request asks for one. The server keeps no replies, so here, too, send the whole conversation every time. A request with `previous_response_id` or an `item_reference` is refused. With Vercel's AI SDK, `providerOptions: { openai: { store: false } }` avoids that. Tools can come in groups or take free text instead of JSON. If such a tool has a grammar, the model reads it, but the runner does not enforce it. `web_search` is left out, and other tools that run at OpenAI are refused.
- Conversations can take turns, for example those of two apps, or a chat and the requests with which Open WebUI suggests questions after each reply. While the server answers one, [the others wait in a file](src/store.blood). On the Mac mini, going back to one of 10,500 tokens took 0.2 seconds until the first text, and reading it again took 7. Conversations often start with the same instructions and tools. The server notices where they part, and from the third one on it goes on from there. The file takes up to 4 GB, and the conversation that was used longest ago leaves it first. `--remember 10` allows 10 GB, and `--remember 0` keeps nothing but the last conversation. The server writes no more than 100 GB in 24 hours, and nothing while less than 10 GB of the disk are free. The file lies in your folder for temporary files, without a name, and is gone when the server ends, even if it crashes. As with every deleted file, its contents stay on the disk until macOS uses the space again.
- These settings work: `max_tokens` or `max_completion_tokens`, `temperature`, `top_k`, `top_p`, `min_p`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `seed`, `stop`, `tools`, `tool_choice`, `parallel_tool_calls`, `response_format`, `stream`, `stream_options.include_usage` and `cache_prompt`, and [those for thinking](#thinking). Without a limit, a reply can take the rest of the context. At most 256 tokens take part in a random choice. The texts in `stop` can have 64 KiB together.
- Notes for OpenAI's own service, such as `metadata` or `store`, change nothing, and neither do other settings that are off. A request that asks for more is refused with a message that says why. That concerns several choices, sound and pictures at web addresses.
- A conversation that does not fit into the context is refused with the code `context_length_exceeded`, as at OpenAI, and the message says how many tokens it has. Many apps know this error and then shorten the conversation. The server does not do that by itself, not even with `"truncation": "auto"`.
- `GET /health` and `GET /v1/models` also answer while a reply runs. The second one tells the names of the model and the length of the context. `--alias NAMES` gives it other names instead of `blood-runner`, for apps that insist on theirs. `--serve 0` picks a free port and prints it.
- The other addresses of OpenAI's service do not exist here, such as `/v1/completions` and `/v1/embeddings`.
- It writes one reply at a time, and up to 200 other requests wait for their turn. If there are more, `/health` waits, too. When a client leaves or closes its sending side, its request is dropped, but a prompt that is being read is read to its end first.
- The server listens on `127.0.0.1` only and has no password. Every program on this Mac can use it, and so can most desktop apps that are made like web pages, pages that this Mac serves itself, and Docker containers, as `http://host.docker.internal:8080/v1`. Sites on the web cannot. Do not make it reachable from the network.

### Codex

[Codex](https://github.com/openai/codex) can use Qwen4 for its work. Its instructions and tools take about 8,000 tokens, and what it reads and writes comes on top, so start the server with a larger context:

```sh
./blood-runner --model qwen4 --metal --ctx 65536 --serve 8080
```

Write this into the file `~/.codex/blood.config.toml`:

```toml
model = "blood-runner"
model_provider = "blood"
model_context_window = 65536
model_reasoning_effort = "none"

[model_providers.blood]
name = "Blood Runner"
base_url = "http://127.0.0.1:8080/v1"
wire_api = "responses"
```

`codex --profile blood` then works with the local model, and `codex` alone as before.

- `model_context_window` is the number after `--ctx`. When a conversation fills nine tenths of it, Codex asks for a summary and goes on with that. The model reads the conversation again for it.
- For harder work, `model_reasoning_effort` can be `low`, `high` or `xhigh`. Without this line, the one in your normal settings counts.
- Codex says that it has no metadata for the model `blood-runner`. That does no harm.
- Codex cannot search the web with it, because that search runs at OpenAI.

This was tested with Codex 0.180.0 on a Mac mini with M5 Pro. The first text of a new session came after about 6.5 seconds, and from the third session on after less than one. In small folders made for the test, Qwen4 repaired a program with failing tests in 20 seconds and renamed a function in several files in 16.

## Limits of the small models

- A Hugging Face folder needs `config.json`, `tokenizer.json` and one safetensors file with BF16, F16 or F32 weights. The file is called `model.safetensors`, or `model.safetensors.index.json` says its name. A GGUF file needs a Qwen2.5 or Qwen3 model with Qwen's tokenizer and weights in F32, F16, Q4_0, Q8_0, Q4_K, Q5_K or Q6_K.
- Qwen3.5's extra prediction block is skipped. Qwen2.5 and Qwen3 cannot see, and Qwen2.5 cannot think.
- On the CPU, all weights are expanded to 32-bit floats when they load, which takes four bytes per parameter (2.4 GB for the 397 MB file). On the GPU they keep their format.
- Weights can take up to 8 GiB. The context can have as many tokens as the model allows, up to 262,144, and take 4 GiB of memory, or 2 GiB on the CPU. That is about 37,000 tokens with Qwen3 0.6B on the GPU.
- Use model files that you trust.

## Source guide

- [Tokenizer](src/tokenizer.blood), [how each model writes a conversation](src/chat.blood), [generation](src/generate.blood) with sampling, [what a reply may say next](src/reply.blood), [thoughts](src/thinking.blood), [chat requests](src/api.blood), [the newer interface](src/responses.blood), [server](src/server.blood), [what a session remembers](src/resume.blood), and how conversations [take turns](src/turns.blood) and [wait in a file](src/store.blood).
- Small models: [on the CPU](src/inference.blood) with [the recurrent part](src/delta.blood) of Qwen3.5, and [on the GPU](src/metal_small.blood) with [kernels](src/shaders_small.blood) that are compiled for the sizes and formats of the model. Where the most likely token wins, the GPU starts on the next one before the program has seen the last.
- Qwen4: [layout and lookup table](src/qwen4.blood), [memory on the GPU](src/metal_qwen4.blood), [shared kernels](src/shaders_qwen4.blood), [a context in four bits](src/shaders_cache.blood) and [sparse attention](src/shaders_qsa.blood). Prompts take [one path](src/qwen4_prompt.blood) with [its own kernels](src/shaders_prompt.blood), generated tokens take [another](src/qwen4_step.blood) with [theirs](src/shaders_step.blood). [The CPU keeps the set of experts](src/qwen4_experts.blood), [the GPU asks for them](src/shaders_ask.blood), and [the extra block guesses](src/qwen4_draft.blood).
- For all of them: [Blood's side of Metal](src/metal.blood), which is a small set of Objective-C calls, [the weights on the GPU](src/metal_model.blood), [the products of prompts](src/shaders_tiles.blood) on the matrix units, and [the choice of the best token](src/shaders.blood).
- Pictures: [from the file to pixels](src/picture.blood), [the layout of the encoder](src/vision.blood), [the encoder on the GPU](src/metal_vision.blood) with [its kernels](src/shaders_vision.blood), and [how pictures get into the text models](src/look.blood).
- JSON: [a schema](src/json_schema.blood) becomes a set of shapes, with [numbers](src/json_number.blood) and [strings](src/json_text.blood) apart, and [the guide](src/json_guide.blood) holds a reply to it. [Tools](src/tools.blood) become shapes, too, and [their calls](src/calls.blood) follow the same guide.

## Tests

`./build.sh` runs the unit tests, most of them on tiny models made in memory. The GPU tests are skipped where there is no suitable GPU. A [small Qwen4](src/small_qwen4_tests.blood) with random weights runs from end to end, and its scores have to be the same to the last bit with and without guesses, and wherever a prompt is cut, goes on from a saved point or comes back from the file. Where it goes on right after its own reply, they can differ by a rounding error, because the tokens of that reply ran one at a time. With the real Qwen4, that is enough to change the wording of an answer now and then. It makes the answers neither better nor worse: in four books, both ways predicted the next token equally well.

These need a real model. The first two start the program and its server, and stop them again. The third checks how the Qwen4 files are read, without running the model.

```sh
python3 tests/smoke.py --model qwen3 --metal
uv run --with openai python tests/sdk.py --model qwen3 --metal
python3 tests/qwen4_layout.py ~/Models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
```

[tests/reference.py](tests/reference.py) compares tokens and greedy replies of the small models with Hugging Face Transformers or llama.cpp, if you have them installed. With `--pictures`, the questions are about pictures:

```sh
python3 tests/reference.py --hf /path/to/Qwen3.5-0.8B
python3 tests/reference.py --hf /path/to/Qwen3.5-0.8B --metal --pictures
python3 tests/reference.py --gguf models/Qwen3-0.6B-Q4_K_M.gguf --llama /path/to/llama.cpp/build/bin
```

## Licence

[MIT](LICENSE), like Blood and llama.cpp. The GGUF format, its [block formats](https://github.com/ggml-org/llama.cpp/blob/b12676/ggml/src/ggml-quants.c) and the [description of the Qwen4 graph](https://github.com/ggml-org/llama.cpp/blob/0a069810e605f3d5486bfea489164dba46647614/src/models/qwen4exp.cpp) that this program follows come from llama.cpp. [NOTICES.md](NOTICES.md) has its licence and says what to pass on with the compiled program. The models have licences of their own. This project has no connection to Alibaba, Unsloth or Apple.
