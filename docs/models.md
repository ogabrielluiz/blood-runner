# Models

So far, Blood Runner runs only models from the Qwen family. These four have been tested. All of them can call [tools](tools.md) and [reply in JSON](json.md).

| Name | Model | Files | [Pictures](pictures.md) | [Thinking](thinking.md) | How to get it |
| --- | --- | ---: | --- | --- | --- |
| `qwen4` | Qwen4 35B A3B, [Unsloth UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/b068eeccbecff93347583944ec4d42bca763b8ce/UD-IQ4_XS) | 33 GB | yes | yes | `./tools/get-qwen4.sh` |
| `qwen3.5` | [Qwen3.5 0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) | 1.8 GB | yes | yes | [`hf download`](#download-a-small-model) |
| `qwen3` | Qwen3 0.6B, [Unsloth Q4_K_M](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF) | 397&nbsp;MB | no | yes | `./tools/get-qwen3.sh` |
| `qwen2.5` | [Qwen2.5 0.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) | 1 GB | no | no | [`hf download`](#download-a-small-model) |

Qwen4 and pictures need macOS 26 or later, because they use Metal 4. The program is built for macOS 15 or later, so the small models may also run there, but it has only been tested on macOS 27.

## Download a small model

`./tools/get-qwen3.sh` puts Qwen3 into the folder `models`. For the other two, use `hf`, the command of Hugging Face. `brew install hf` installs it, and [its guide](https://huggingface.co/docs/huggingface_hub/guides/cli) shows other ways.

```sh
hf download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17
hf download Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775
```

## Choose a model

Pass `--model` a name from the table, or the path of a model file or folder. Without `--model`, Blood Runner takes the name or path in the variable `BLOOD_MODEL`. If that is not set, it takes the first model it finds, in the order `qwen2.5`, `qwen3.5`, `qwen3`, `qwen4`.

It looks for them here:

| Name | Place |
| --- | --- |
| `qwen4` | `~/Models/Qwen4-35B-A3B-UD-IQ4_XS` |
| `qwen3` | the folder `models` in the place where you start Blood Runner |
| `qwen3.5` and `qwen2.5` | Hugging Face's cache, which is `~/.cache/huggingface/hub` unless `HF_HUB_CACHE` or `HF_HOME` name another place |

`./blood-runner --list-models` shows which of the four are on this Mac. `./blood-runner --model qwen4 --inspect` checks the files of a model and prints its layout without running it.

`--metal` runs a model on the GPU. Qwen4 needs it. The three small models also run on the CPU without it.

## Qwen4 35B

`./tools/get-qwen4.sh` downloads three files into `~/Models/Qwen4-35B-A3B-UD-IQ4_XS`: the model in two files of 20.5 GB and 11.5 GB, and its picture encoder of 0.9 GB. Then it checks them against known checksums. If the download stops, run the script again to continue it. If you keep the files in another place, pass the path of the first one to `--model`.

Only this version of Qwen4 works. Blood Runner reads the formats that Unsloth chose for UD-IQ4_XS and refuses files in other formats.

Qwen4 was tested on a Mac with 24 GB of memory, which has room for one Qwen4 at a time. On the Mac mini with M5 Pro, it is ready 3 to 7 seconds after the start.

The context has 2,048 tokens unless you ask for more with `--ctx`, up to 262,144. [How a large model fits](how-it-works.md) shows what a longer context costs.

## Other files of the small models

Another Qwen2.5, Qwen3 or Qwen3.5 model may work with `--model PATH`, if it fits these limits:

- A Hugging Face folder needs `config.json`, `tokenizer.json` and one safetensors file with BF16, F16 or F32 weights. The file is called `model.safetensors`, or `model.safetensors.index.json` says its name.
- A GGUF file needs a Qwen2.5 or Qwen3 model with Qwen's tokenizer and weights in F32, F16, BF16, Q4_0, Q8_0, Q4_K, Q5_K or Q6_K.
- On the GPU, the weights keep their format and the file can take up to 8 GiB.
- On the CPU, all weights are expanded to 32-bit floats when they load, which takes four bytes per parameter. That is 2.4 GB for the 397 MB file of Qwen3. A model can have up to 2.1 billion parameters there.
- The context can have as many tokens as the model allows, up to 262,144. It can take up to 4 GiB of memory on the GPU and up to 2 GiB on the CPU. For Qwen3 0.6B on the GPU, 4 GiB is enough for about 37,000 tokens.
- Qwen3.5's extra prediction block is skipped.

Only use model files that you trust.

## Free up disk space

These places hold everything that the build and the downloads leave on your Mac:

| Place | What it has |
| --- | --- |
| the folder `blood-runner` | the program, the compiler and `models/` with Qwen3 |
| `~/Models/Qwen4-35B-A3B-UD-IQ4_XS` | Qwen4, 33 GB |
| Hugging Face's cache | Qwen3.5 and Qwen2.5 |
| `~/.cache/blood` | the cache of the compiler, about 400 MB after the first build |
