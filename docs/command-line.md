# Command line

This sends one prompt and prints the reply:

```sh
./blood-runner --model qwen4 --metal "Qual é a capital do Brasil?"
```

`--model` takes the name of [a tested model](models.md), or the path of a model file or folder. Most examples below leave it out. Blood Runner then uses the model in the variable `BLOOD_MODEL`, or [the first one it finds](models.md#choose-a-model).

## Chat

```sh
./blood-runner --model qwen4 --metal --ctx 8192 --chat
```

Each line that you type is a message, except for these commands:

| Command | What it does |
| --- | --- |
| `/image FILE` | Shows the model a picture with the next message |
| `/reset` | Forgets the conversation |
| `/exit` or `/quit` | Closes the chat |

If you paste a text with several lines, each of them becomes a message of its own. A line can have up to about 1,000 letters, because macOS takes no more from a Terminal window. If Return does nothing, the line is too long, and Ctrl-U clears it. For longer texts, use [`--stdin`](#prompts-from-files-and-scripts) or [an app](server.md).

If a message does not fit into the context any more, Blood Runner says so and keeps the conversation without it. `/reset` makes room. If the messages come from a file or another program, or if you use `--json`, the chat ends there instead.

## Prompts from files and scripts

`--stdin` reads one prompt with any number of lines:

```sh
printf 'Translate to English.\nBom dia!\n' | ./blood-runner --metal --stdin
```

`--batch` answers each line on its own and writes one JSON object per line. It skips empty lines. If a line gets no reply, for example because it is too long, its object has an `error`, and Blood Runner continues with the next line. At the end, its exit status is then 1:

```sh
printf 'Reply with OK only.\nWhat is 2 + 2?\n' | ./blood-runner --metal --batch -n 12
```

`--raw` continues a text without turning it into a chat message:

```sh
./blood-runner --metal --raw --json -n 16 "The capital of Brazil is"
```

`--tokenize` prints the token IDs of a text:

```sh
./blood-runner --tokenize "Olá, mundo!"
```

## Random choices

The most likely token wins unless you set a `--temperature` or let the model [think](thinking.md#random-choices). Random choices differ each time, unless you give a `--seed`:

```sh
./blood-runner --metal --system "Answer in Portuguese." --temperature 0.7 --top-k 20 --seed 7 "Explain rain."
```

`--top-k`, `--top-p` and `--min-p` leave out unlikely tokens. `--presence-penalty`, `--frequency-penalty` and `--repetition-penalty` can make a model repeat itself less. For replies without thinking, Qwen recommends these settings:

| Model | Settings |
| --- | --- |
| Qwen4 | `--temperature 0.7 --top-p 0.8 --top-k 20 --presence-penalty 1.5` |
| Qwen3.5 | `--temperature 1 --top-k 20 --presence-penalty 2` |
| Qwen3.5, about pictures | `--temperature 0.7 --top-p 0.8 --top-k 20 --presence-penalty 1.5` |
| Qwen3 | `--temperature 0.7 --top-p 0.8 --top-k 20` |
| Qwen2.5 | `--temperature 0.7 --top-p 0.8 --top-k 20 --repetition-penalty 1.1` |

## Timings

`--stats` writes timings to stderr. `--json` puts them next to the text and the token IDs. The time to the first token includes reading the prompt, but not loading the model.

## All options

| Option | What it does | Default |
| --- | --- | --- |
| `--model PATH` | Chooses the [model](models.md), by its name or by the path of its file or folder | `BLOOD_MODEL`, or the first model found |
| `--metal` | Runs the model on the GPU | on the CPU |
| `--ctx N` | Sets the size of the context in tokens, for the prompt and the reply together | 2,048 |
| `-n N`, `--max-tokens N` | Limits a reply to N tokens | the rest of the context, or 128 with `--raw` and no `--schema` |
| `--chat` | Keeps a conversation in the terminal | one reply |
| `--stdin` | Reads one prompt from stdin, up to 16 MiB | the prompt is an argument |
| `--batch` | Answers every line of stdin on its own | |
| `--raw` | Continues the text, without a chat message around it | a chat message |
| `--system TEXT` | Sets the system message | none, except for Qwen2.5, which has one of its own |
| `--think LEVEL` | Sets how much the model [thinks](thinking.md): `off`, `low`, `high` or `xhigh` | `off` |
| `--schema FILE` | Holds every reply to the [JSON schema](json.md) in this file | any text |
| `--stop TEXT` | Ends a reply before this text. Can be used several times | |
| `--image FILE` | Shows the model a [picture](pictures.md). Can be used several times | |
| `--image-tokens N` | Limits a picture to N tokens, 64 to 4,096 | a quarter of the context, but at least 64 and at most 4,096 |
| `--mmproj FILE` | Reads the picture encoder of Qwen4 from this file | `mmproj-F16.gguf` in the folder of the model |
| `--temperature T` | Sets how random the choices are, from 0 for the most likely token up to 5 | 0 |
| `--top-k N` | Chooses among the N most likely tokens, 1 to 256 | 40 |
| `--top-p P` | Of these, keeps the most likely ones until their chances add up to P, 0 to 1 | 1 |
| `--min-p P` | Drops tokens with less than this fraction of the most likely token's chance, 0 to 1 | 0 |
| `--presence-penalty X` | Above 0, lowers the chance of tokens that are already in the reply. Below 0, raises it. -2 to 2 | 0 |
| `--frequency-penalty X` | Does the same, but once for each time that the token is in the reply. -2 to 2 | 0 |
| `--repetition-penalty X` | Above 1, lowers the chance of tokens that are in the prompt or the reply, 0.1 to 2 | 1 |
| `--seed N` | Repeats the same random choices | different each time |
| `--serve PORT` | Starts the [server](server.md). With 0, it picks a free port and prints it | |
| `--alias NAMES` | Gives the model these names for `--serve`, separated by commas | `blood-runner` |
| `--remember N` | Keeps what the model has read of [earlier conversations](server.md#several-conversations) in a file of up to N gigabytes, 0 to 1,000. Needs `--serve` and `--metal` | 4 |
| `--resident-layers N` | Sets the memory for [Qwen4's experts](how-it-works.md#room-for-other-programs), as a number of layers of 416 MiB each, 0 to 40, but at least 624 MiB | what fits |
| `--no-draft` | Turns off [guessed tokens](how-it-works.md#guessed-tokens) | on for Qwen4 |
| `--stats` | Writes timings to stderr | |
| `--json` | Writes JSON with the text, the token IDs and the timings | text |
| `--list-models` | Shows which of the four tested models are on this Mac | |
| `--inspect` | Checks the files of a model and prints its layout | |
| `--tokenize` | Prints the token IDs of a text | |
| `--tokenize-chat` | Prints the token IDs of a first message with its chat format | |
| `--` | Ends the options. What follows is the prompt, even if it starts with a dash | |
| `-h`, `--help` | Shows the options | |

When a model thinks, `--temperature`, `--top-p`, `--top-k` and `--presence-penalty` have [other defaults](thinking.md#random-choices).

`--schema`, `--stop` and `--image` are for replies on the command line. With `--serve`, each request brings its own. `--system`, `--think` and `--image` do not work with `--raw`.
