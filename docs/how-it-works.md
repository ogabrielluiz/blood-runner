# How a large model fits and what makes it fast

This page is about Qwen4 35B, the largest model that Blood Runner runs so far. It has 40 layers, and every token passes through all of them. Each layer has 256 small networks called experts, which makes 10,240 in all, and a token uses only eight of them in each layer. Such a model is called a mixture of experts. The files take 33 GB, but the model runs on a Mac with 24 GB of memory, because the parts that do not fit stay on the disk until a token needs them.

| Part of the files | Size | Where it is while the model runs |
| --- | ---: | --- |
| Experts | 17.45&nbsp;GB | In memory as far as they fit, and the others on the disk |
| A lookup table | 11.52&nbsp;GB | On the disk. Only the rows that a token needs are read |
| All other weights | 2.71 GB | In memory |
| Picture encoder | 0.90 GB | On the disk. It is read for each new picture |
| Input embeddings, which turn tokens into numbers | 0.35 GB | On the disk. Only the rows that a token needs are read |

The experts and the other weights together take 20.2 GB. On the Mac mini with 24 GB, Metal recommends no more than 19.1 GB for the GPU, and the context needs some of that, too.

## Experts in memory

Blood Runner [keeps the experts used most recently](../src/qwen4_experts.blood) in memory that the GPU holds from the start, whatever layer they belong to. While it reads a long prompt, every layer keeps a share of that memory.

How many experts fit depends on the context. This table is for a single prompt on a Mac with 24 GB. The chat and the server hold about 120 fewer, because they keep copies of the model's running state.

| `--ctx` | Experts in memory, of 10,240 |
| ---: | ---: |
| 2048 | 8,778 |
| 32768 | 8,586 |
| 65536 | 8,448 |
| 131072 | 8,171 |
| 262144 | 7,617 |

When a token needs an expert that is not in memory, the kernel on the GPU asks the CPU for it and waits in the middle of its work. That relies on a memory scope that Apple's compiler accepts but does not document. Without it, Blood Runner still works but is slower.

The picture at the top of the [README](../README.md) shows the model during one reply. The question had 35 tokens and the reply 121, with a context of 32,768 tokens. Each row is one of the 40 layers, the first at the top. The experts in it stand in the order of their last use, the latest on the left. Those that were not needed come after them:

| Experts | Color | What they did |
| ---: | --- | --- |
| 4,053 | red | wrote the reply |
| 1,275 | orange | only read the question |
| 3,258 | yellow | were not needed, and were in memory at the end |
| 1,654 | pale | were not needed, and were only on the disk at the end |

## Guessed tokens

The model file has an extra block that [guesses one more token](../src/qwen4_draft.blood). Blood Runner runs this guess through the model together with the last certain token. If the model then chooses the same token, Blood Runner already has the scores for the one after it. A wrong guess costs a little time and never changes the text, at any temperature. `--no-draft` turns guesses off.

## Long prompts

A prompt runs [layer by layer](../src/qwen4_prompt.blood), up to 4,096 tokens at a time. While the GPU works on the experts that are there, the missing ones load.

Most of the work is the multiplication of large matrices, which Blood Runner leaves to [Metal 4](../src/shaders_tiles.blood). The GPU of the M5 has units of its own for that. Older chips do without, so expect them to read long prompts more slowly. For these multiplications, weights and inputs are rounded to 16-bit floats, as in llama.cpp.

## Long contexts

Qwen4 was trained to read its context in [four bits](../src/shaders_cache.blood), so Blood Runner keeps it that way. These are the keys and values of attention, and every 16 of these numbers share a scale of eight bits. A token takes about 7 KB, and 262,144 tokens take 1.9 GB. After the first 2,000 or so, a token no longer looks at all the others. [An index](../src/shaders_qsa.blood) chooses 512 groups of four for it.

On a Mac mini with M5 Pro, the first text came after 46 seconds with a prompt of 60,000 tokens, and after 3 minutes and 22 seconds with one of 249,000. For every later question, it came after 0.1 seconds. In four texts of 60,000 to 249,000 tokens, Qwen4 found all of the 80 facts that were hidden there.

## Memory between requests

While they wait, the chat and the server [hold the model in memory](../src/idle.blood) for three minutes. After that, macOS can give most of the memory to other programs. In a test, the first text of the next reply came after 0.3 seconds instead of 0.1, and after 1.4 seconds when another program had used the memory in between.

## Room for other programs

The experts fill the memory that Metal recommends for the GPU, except for 1 GiB. On a Mac with 24 GB, Blood Runner takes about 18 GB in all.

If your Mac runs short of memory, close other programs, or give the experts less with `--resident-layers 16`. Blood Runner then loads them from the disk more often. A smaller `--ctx` alone frees no memory, because more experts fill the space. `--stats` shows how many experts are held and how many had to be loaded. If another program holds the GPU's memory, a request fails and says so.

The [picture encoder](pictures.md) stays out of memory, too. Blood Runner [reads its weights from the file](../src/metal_vision.blood) for each new picture, so the experts have as much memory as before.
