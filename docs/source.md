# Source guide and tests

Blood Runner is a [Blood](https://github.com/anomalyco/blood) package. All of the program is in [src](../src). The files whose names end in `_tests` hold the tests.

## All models

- **Start.** [The commands](../src/main.blood) and [their options](../src/options.blood).
- **Files of a model.** [GGUF files](../src/gguf.blood), [safetensors files](../src/weights.blood) and [weights that stay in their file](../src/disk.blood).
- **From a request to a reply.** The [tokenizer](../src/tokenizer.blood), [how each model writes a conversation](../src/chat.blood), [generation](../src/generate.blood) with its random choices, [what a reply can say next](../src/reply.blood) and [thoughts](../src/thinking.blood).
- **Server.** [Chat requests](../src/api.blood), [the Responses API](../src/responses.blood) and [the connections of the clients](../src/server.blood).
- **Conversations.** [What a session remembers](../src/resume.blood), and how conversations [take turns](../src/turns.blood) and [wait in a file](../src/store.blood).
- **GPU.** [Blood's side of Metal](../src/metal.blood), which is a small set of Objective-C calls, and [the weights on the GPU](../src/metal_model.blood). All text models share [some kernels](../src/shaders.blood), such as the one that chooses the best token, and [the matrix multiplications of prompts](../src/shaders_tiles.blood).
- **JSON.** [A schema](../src/json_schema.blood) becomes a set of shapes, with files of their own for [numbers](../src/json_number.blood) and [strings](../src/json_text.blood). [The guide](../src/json_guide.blood) then keeps a reply to them.
- **Tools.** [Tools](../src/tools.blood) become shapes, too, and [their calls](../src/calls.blood) follow the same guide.
- **Pictures.** [From the file to pixels](../src/picture.blood), [the layout of the encoder](../src/vision.blood), [the encoder on the GPU](../src/metal_vision.blood) with [its kernels](../src/shaders_vision.blood), and [how pictures get into the text models](../src/look.blood).

## Small models

They run [on the CPU](../src/inference.blood), with [the recurrent part](../src/delta.blood) of Qwen3.5. They also run [on the GPU](../src/metal_small.blood), with [kernels](../src/shaders_small.blood) that are compiled for the sizes and formats of the model. If a reply takes the most likely token each time, the GPU starts on the next token before the program has seen the last one.

## Qwen4

- **Model.** [Layout and lookup table](../src/qwen4.blood), [memory on the GPU](../src/metal_qwen4.blood), [shared kernels](../src/shaders_qwen4.blood), [a context in four bits](../src/shaders_cache.blood) and [sparse attention](../src/shaders_qsa.blood).
- **Speed.** Prompts take [one path](../src/qwen4_prompt.blood) with [its own kernels](../src/shaders_prompt.blood), and generated tokens take [another](../src/qwen4_step.blood) with [theirs](../src/shaders_step.blood).
- **Experts and guesses.** [The CPU keeps the set of experts](../src/qwen4_experts.blood), [the GPU asks for them](../src/shaders_ask.blood), and [the extra block guesses](../src/qwen4_draft.blood).

[How a large model fits](how-it-works.md) explains the ideas behind these files.

## Tests

`./build.sh` runs the unit tests before it builds the program. None of them needs a downloaded model. Those that run a model make a tiny one with random weights. Tests of the GPU are skipped if there is no suitable GPU.

Three tests run at a time. Together they take up to 5.4 GB of memory and 2 GB of the disk. On a Mac with 8 GB of memory, the script runs only one at a time, which takes up to 2.2 GB of memory. To do the same on another Mac with little free memory:

```sh
BLOOD_JOBS=1 ./build.sh
```

If some tests fail, another program may hold a model in the GPU's memory. Quit it and run the script again.

One of the tiny models is [a small Qwen4](../src/small_qwen4_tests.blood) that runs from end to end. Its scores have to be the same to the last bit with and without guesses. They also have to stay the same when Blood Runner cuts a prompt in another place, continues from a saved point, or loads a conversation from the file.

There is one exception. When the model continues after its own reply, the scores can differ by a rounding error, because the tokens of that reply ran one at a time. With the real Qwen4, such an error sometimes changes the wording of the next reply. The replies do not get better or worse by that. In a test with four books, both ways predicted the next token equally well.

### Tests with a real model

The first two start the program and its server, and stop them again. The third checks how the Qwen4 files are read, without running the model.

```sh
python3 tests/smoke.py --model qwen3 --metal
uv run --with openai python tests/sdk.py --model qwen3 --metal
python3 tests/qwen4_layout.py ~/Models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
```

[tests/reference.py](../tests/reference.py) compares the tokens and replies of the small models with those of Hugging Face Transformers or llama.cpp, if you have them installed. With `--pictures`, the questions are about pictures:

```sh
python3 tests/reference.py --hf /path/to/Qwen3.5-0.8B
python3 tests/reference.py --hf /path/to/Qwen3.5-0.8B --metal --pictures
python3 tests/reference.py --gguf models/Qwen3-0.6B-Q4_K_M.gguf --llama /path/to/llama.cpp/build/bin
```
