<img src="docs/header.png" alt="Blood Runner" width="100%">

<sub>Qwen4 35B has 10,240 small networks called experts. Each tiny dash is one of them, during a single reply on a Mac mini with 24 GB of memory. The red ones wrote the reply, the orange ones only read the question, the yellow ones waited in memory, and the pale ones waited on the disk.</sub>

Blood Runner runs Qwen language models on Macs with Apple Silicon. The largest is Qwen4 35B. Its files take 33 GB, and it runs on a Mac with 24 GB of memory. That works because the model uses only a small part of itself for each token, which is a word or a piece of a word. Blood Runner keeps the most recently used parts in memory and reads the others from the disk when the model needs them ([how it works](docs/how-it-works.md)). On a Mac mini with M5 Pro and 24 GB, Qwen4 35B writes replies to questions at about 100 tokens per second. On the same Mac, llama.cpp reached 70 with the best of its setups ([comparison](#speed)).

You can chat in the terminal, [send prompts from scripts](docs/command-line.md), or [connect an app](#use-it-from-an-app) to a local server that follows OpenAI's API. [Codex](docs/codex.md), OpenAI's coding agent, can use it, too. Qwen4 can [look at pictures](docs/pictures.md), [call the tools of an app](docs/tools.md), [think before it answers](docs/thinking.md) and [reply in JSON](docs/json.md) that follows a schema. The smaller models can do [some of this](#models).

The whole program, from the tokenizer to the server, is written in the programming language [Blood](https://github.com/anomalyco/blood), with Metal kernels for the GPU. It needs no Python and no other inference library.

Blood Runner writes one reply at a time, and it only runs Qwen models. For several replies at once or for other models, use [llama.cpp](https://github.com/ggml-org/llama.cpp).

## Start here

For Qwen4 35B you need:

- a Mac with Apple Silicon, macOS 26 or later and at least 24 GB of memory
- 36 GB of free disk space
- the Xcode Command Line Tools: `xcode-select --install`

So far, Qwen4 was only tested on one Mac, a Mac mini with M5 Pro ([limits](#limits)). The first steps use a small model, so you can see whether Blood Runner works on your Mac before you download 33 GB.

First quit other programs that keep a model in memory, such as LM Studio or Ollama. Then open Terminal and build Blood Runner. The last two lines download the small model, which has 397 MB, and ask it a question:

```sh
git clone https://github.com/ogabrielluiz/blood-runner.git
cd blood-runner
./build.sh
./tools/get-qwen3.sh
./blood-runner --model qwen3 --metal "What is the capital of Brazil?"
```

`build.sh` downloads the Blood compiler into this folder, checks it against a known checksum, runs [the tests](docs/source.md#tests) and writes the program `./blood-runner`. The first time, that takes about three minutes on a Mac with M3 Max. The small model gets many facts wrong, but if it answers, the build works.

Now get Qwen4 35B and chat with it. Only [one version of its files](docs/models.md#qwen4-35b) works. If you already have it, you do not need to download it again.

```sh
./tools/get-qwen4.sh
./blood-runner --model qwen4 --metal --ctx 8192 --chat
```

`get-qwen4.sh` downloads three files into `~/Models`, 33 GB in all, and checks them. At 100 Mbit/s, that takes about 45 minutes. If the download stops, run the script again to continue it. `--metal` runs the model on the GPU. `--ctx 8192` sets the size of the context, which holds the conversation and the next reply. 8,192 tokens are about 6,000 English words.

The chat looks like this:

```
Qwen ready. /image FILE shows a picture with the next message. /reset clears the conversation. /exit quits.
you › What is the capital of Brazil? One sentence, please.
qwen › The capital of Brazil is Brasília.
you › And of Portugal?
qwen › The capital of Portugal is Lisbon.
```

While Qwen4 runs, it takes about 18 GB of memory. Three minutes after the last reply, other programs can have most of it back.

To update Blood Runner, run `git pull` and `./build.sh` in its folder. [Command line](docs/command-line.md) has more examples and all options. [Free up disk space](docs/models.md#free-up-disk-space) lists what the build and the downloads leave on your Mac.

## Use it from an app

Close the chat first with `/exit`, because a Mac with 24 GB has room for only one Qwen4. Then start the server:

```sh
./blood-runner --model qwen4 --metal --ctx 32768 --serve 8181
```

The server is ready when it prints `Blood Runner listening on http://127.0.0.1:8181/v1`. To try your app before the large download, use `--model qwen3` here. In the app, enter this address and the model name `blood-runner`. If the app insists on a key, any text will do. Blood Runner has no window of its own, but an app such as [Open WebUI](https://github.com/open-webui/open-webui) can give it one. For an app that runs in Docker, the address is `http://host.docker.internal:8181/v1`.

To test the server, open another Terminal window:

```sh
curl http://127.0.0.1:8181/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "What is the capital of Brazil?"}]}'
```

Ctrl-C ends the server. It has no password and only answers programs on the same Mac. Do not make it reachable from the network. [Connect an app](docs/server.md) says how large the context should be and what to do if something goes wrong. The [API reference](docs/api.md) lists every setting.

## Speed

On 29 December 2026, Blood Runner and llama.cpp ran the same Qwen4 35B files with the same prompts on a Mac mini with M5 Pro and 24 GB. The parts of the model that belong in memory take 20.2 GB, and on this Mac, Metal recommends a limit of 19.1 GB for the GPU. Blood Runner was made for Macs like this one, where the model does not fit.

| | Blood Runner | llama.cpp b13792 |
| --- | ---: | ---: |
| Replies to questions | 99 tokens/s | 70 tokens/s |
| Replies about long texts | 73 tokens/s | 55 tokens/s |
| Wait for the first text, new question | 0.14 s | 0.15 s |
| Wait for the first text, prompt of 25,030 tokens | 25.9 s | 39.5 s |
| Wait for the first text, follow-up to a long text | 0.17 s | 0.15 s |

What to know about these numbers:

- **llama.cpp.** Each row has the best result of five setups, which were chosen from more than 100. In every row, that is a setup with the context in 8 bits, which takes less memory and rounds more than its default of 16.
- **Blood Runner.** It kept the context in 32 bits. It ran after llama.cpp and did not take turns with it ([why](benchmarks/README.md#what-was-the-same)).
- **Runs.** Each number is a median of three complete runs. Three more runs of llama.cpp were stopped because memory ran short, and they do not count.
- **Sizes.** The questions had a context of 8,192 tokens and replies of up to 256. The long texts had a context of 32,768 and replies of up to 128.
- **Rounding.** Both programs round the model's numbers. At 2,044 places in three texts, Blood Runner chose the same next token as a slow version of itself with 32-bit numbers 95.9% of the time, and llama.cpp 95.8% ([details](benchmarks/README.md#do-both-write-the-same-text)).
- **Other Macs.** With more memory, or with a higher limit for the GPU on the same Mac, the difference may be smaller, or llama.cpp may be faster. That was not measured.

The author of Blood Runner made this comparison. [The benchmark page](benchmarks/README.md) has all numbers, the replies, and the commands to repeat it.

Since then, Blood Runner has become faster with long texts. It now also keeps the context in four bits. That leaves more memory for the model and costs [a little accuracy](benchmarks/README.md#the-current-version). On 30 December, the version in this repository and the one in the table took turns at the same test, beside a virtual machine. llama.cpp did not take part. The new version wrote replies about long texts at 87 tokens per second instead of 74. With the prompt of 25,030 tokens, its first text came after 20 seconds instead of 25.

## Models

| Name | Model | Files | Can also |
| --- | --- | ---: | --- |
| `qwen4` | Qwen4 35B | 33 GB | look at pictures, think |
| `qwen3.5` | Qwen3.5 0.8B | 1.8 GB | look at pictures, think |
| `qwen3` | Qwen3 0.6B | 397 MB | think |
| `qwen2.5` | Qwen2.5 0.5B | 1 GB | |

All four can chat, call tools and reply in JSON. `./tools/get-qwen4.sh` and `./tools/get-qwen3.sh` download two of them. [Models](docs/models.md) has the commands for the other two, and says which other files may work. Qwen4 and pictures need macOS 26 or later.

## Limits

- Blood Runner was only tested on two Macs, both with macOS 27: a Mac mini with M5 Pro and 24 GB of memory, and a MacBook Pro with M3 Max. Qwen4 only ran on the mini. How fast it is on other Macs is not known. Chips before the M5 have no GPU units for matrix multiplication, so expect them to read long prompts more slowly.
- There is no ready-made program to download. You build it with `build.sh`.
- The server has no embeddings and no `/v1/completions`.

## Documentation

- [Models](docs/models.md): where to get them, where Blood Runner looks for them, which other files may work, and how to free up disk space
- [Command line](docs/command-line.md): chat, scripts, random choices and all options
- [Connect an app](docs/server.md): address, size of the context, several conversations, and help with errors
- [API reference](docs/api.md): endpoints, settings, replies and errors of the server
- [Codex](docs/codex.md): how to use it with Qwen4
- [Thinking](docs/thinking.md), [pictures](docs/pictures.md), [tools](docs/tools.md) and [replies in JSON](docs/json.md): how to ask for them, and their limits
- [How Qwen4 35B fits and what makes it fast](docs/how-it-works.md)
- [Source guide and tests](docs/source.md)
- [Benchmarks](benchmarks/README.md): the comparison with llama.cpp

## License

Blood Runner has the [MIT license](LICENSE), like Blood and llama.cpp. It follows llama.cpp in the GGUF format, its [block formats](https://github.com/ggml-org/llama.cpp/blob/b12676/ggml/src/ggml-quants.c) and the [steps of Qwen4](https://github.com/ggml-org/llama.cpp/blob/0a069810e605f3d5486bfea489164dba46647614/src/models/qwen4exp.cpp). [NOTICES.md](NOTICES.md) has the license of llama.cpp and says what to pass on with the compiled program. The models have licenses of their own. Blood Runner has no connection to Alibaba, Unsloth or Apple.
