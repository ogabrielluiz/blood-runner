# Blood Runner and llama.cpp on the same Mac

Both programs ran the same model file with the same prompts on a Mac mini with M5 Pro and 24 GB, on 29 December 2026. [compare.py](../tools/compare.py) made these numbers. The [result file](qwen4-35b.json) next to this page has every reply of the complete runs with its times.

| | Blood Runner | llama.cpp | Its best setup | llama.cpp, context in 8 bits |
| --- | ---: | ---: | --- | ---: |
| Tokens per second, questions | 99 | 68 | 3 guesses, batches of 256 | 70 |
| First text, new question | 0.14 s | 0.16 s | no guesses, no checkpoints | 0.15 s |
| First text, follow-up to a question | 0.10 s | 0.13 s | no guesses, no checkpoints | 0.13 s |
| Tokens per second, long texts | 73 | 54 | no guesses, no checkpoints | 55 |
| First text, 1,011 tokens | 0.92 s | 1.37 s | no guesses, no checkpoints | 1.26 s |
| First text, 3,174 tokens | 2.51 s | 4.39 s | no guesses, no checkpoints | 4.29 s |
| First text, 9,055 tokens | 7.48 s | 12.8 s | no guesses, no checkpoints | 12.8 s |
| First text, 25,030 tokens | 25.9 s | 40.7 s | no guesses, no checkpoints | 39.5 s |
| First text, follow-up to a long text | 0.17 s | 0.16 s | no guesses, no checkpoints | 0.15 s |

Each number is a median, first over the runs of a reply and then over the replies. llama.cpp ran in two setups with its context in 16 bits, its default. Each row shows the one that did best in it, so two rows can come from different setups. [All numbers](#all-numbers) has them apart. The last column has the best of three setups of llama.cpp with a context in 8 bits, which takes less memory and rounds more. Blood Runner kept 32 bits for this model when this was measured. It now keeps four, and [the current version](#the-current-version) is faster with long texts.

No other program held much of the memory. Still, llama.cpp needs about 20 GB for this model, so macOS swapped while it ran. Blood Runner keeps fewer experts in memory and reads the others from the disk when it needs them. To protect the rest of the Mac, a guard looked once a second and stopped the server, of either program, when macOS's memory warning reached its highest level. In the three rounds, that ended two of llama.cpp's 30 runs and none of Blood Runner's 6. What had failed ran again, until each setup had three complete runs of both tests. In all, 3 of llama.cpp's 33 runs failed. The numbers are the medians of the complete runs. [With less free memory](#with-less-free-memory) has the same test beside a virtual machine.

## What was the same

- **Machine.** A Mac mini with M5 Pro, 15 processor cores, 16 GPU cores and 24 GB, with macOS 27.3. Only background services ran beside the test. Each completed run started when other programs used less than one processor core. At the end of 8 of these 36 runs, all of them with llama.cpp, they used one core or more, 3.4 at most. The virtual machine that this Mac usually runs was off. Both programs took the 18,186 MiB that Metal recommends on this Mac as their limit for GPU memory.
- **Model.** Qwen4 35B A3B in Unsloth's UD-IQ4_XS version. Both programs read the same two files. [get-qwen4.sh](../tools/get-qwen4.sh) downloads and checks them.
- **Requests.** Both ran as servers and got the same requests from the same client. It took the time from sending a request to each piece of text that came back. "First text" is the time until the first piece that is not empty. "Tokens per second" is the number of tokens after the first one, divided by the time from the first piece to the last. Before the first round, a check made sure that both programs turn the first prompt of every conversation into the same tokens.
- **Settings.** The same context, one request at a time, no thinking phase, and always the most likely token (temperature 0).
- **Order.** Every setup got a fresh server for each test in each of three rounds. The setup that started one round went last in the next. Runs that failed were repeated after these rounds, in the same way. Each server first answered the same short request twice, before the clock started.
- **One exception.** An older build of Blood Runner took part in these rounds by mistake. Its runs do not count, but the result file keeps them: 102 tokens per second for the questions and 74 for the long texts. The right build ran its three rounds one after another, 14 minutes after the last run of llama.cpp. The virtual machine had run in between and was off again. Then llama.cpp without guesses ran once more as a check, and it was not faster than before. It wrote 57 tokens per second for the questions (57 to 58 in the rounds before) and 48 for the long texts (44 to 54). The first text took 14.8 s for 9,055 tokens (12.7 to 13.5 s before) and 46.6 s for 25,030 tokens (39.9 to 45.4 s before). The tables have its earlier, better runs.

There were two tests:

- **Questions.** The first two questions of each of the eight kinds in [MT-Bench](https://github.com/lm-sys/FastChat/blob/587d5cfa1609a43d192cedb8441cac3c17db105d/fastchat/llm_judge/data/mt_bench/question.jsonl), each with its follow-up. That makes 32 replies of up to 256 tokens, in a context of 8,192. The longest prompt and its reply need 613 tokens of that. Of the 32 replies, 21 of Blood Runner's and 20 to 21 of llama.cpp's end at the limit.
- **Long texts.** Four parts of the [manual of llama.cpp's server](https://github.com/ggml-org/llama.cpp/blob/6a1e889f728c662bff50916d71152465b059c69f/tools/server/README.md), each with a request for a summary and a follow-up question. That makes 8 replies of up to 128 tokens, in a context of 32,768. The longest prompt and its reply need 25,311 tokens of that. Of the 8 replies, 8 of Blood Runner's and 7 to 8 of llama.cpp's end at the limit.

A follow-up contains the reply that the same program gave before, as in a real chat. Where the programs answered differently, the follow-ups are not the same to the last word. The tables below show how many new tokens each program read in them and how many tokens it wrote. The chat template removes spaces at the end of a reply. If the limit ends a reply right after some, the program may have to read most of the conversation again. In every round, that happened to Blood Runner in one conversation (coding 122: 314 tokens, first text after 0.31 s) and to a setup of llama.cpp in another (writing 81: 284 tokens, first text after 0.71 s).

## How llama.cpp was set up

llama.cpp was the ready-made b13792. When the comparison started, two newer versions were out, b13793 and b13795. Their [changes](https://github.com/ggml-org/llama.cpp/compare/b13792...b13795) are for NVIDIA cards, for the BitNet model and in scripts that write model files. The log of b13792 says that it can use the M5's own GPU units for matrix multiplication (`has tensor = true`). The model needs more than the memory that Metal recommends for the GPU on this Mac, so llama.cpp leaves part of it to the processor. How it does that matters a lot, so many setups were tried first, on questions and a text that are not in the tests. 74 of this version and 44 of two earlier ones ran beside a virtual machine, which left less free memory. Then 16 ran with the memory free: those that had been best beside the virtual machine, others that had come close or had failed there for lack of memory, a few that change one more option, and llama.cpp as it comes.

The setups that did best at something took part in the comparison: at tokens per second, at the time to the first text of a new prompt, or at that of a follow-up, each with the questions and with the long text. With the memory free, each ran once, and those that failed one of the two could not take part. This rule was used for the setups with a context in 16 bits, which gave two, and once more for those with 8 bits, which gave three. The setups for the test beside the virtual machine were chosen in the same way. There, the median counts where a setup ran more often with the current model file, and one that failed the questions or the long text in half of its runs or more was out. One more with 8 bits took part from the start.

These options mattered most:

- `--fit-target` is the GPU memory that llama.cpp tries to leave free when it places the model, 1 GiB unless you say otherwise. With less, more of the model runs on the GPU.
- `--cache-ram 0` keeps no copies of earlier conversations. They took memory that the model needed. The last conversation stays in the context, so a follow-up does not start over.
- `--load-mode none` reads the weights into memory instead of mapping the file. `--load-mode mlock` does that, too, and asks macOS to neither compress nor swap the experts that stay with the processor. If macOS refuses, llama.cpp prints a warning and goes on. In a check on this Mac, macOS did as asked. All five setups in the comparison have it.
- `--spec-type` says where guesses for the next tokens come from. `draft-mtp` takes the extra block of the model, as Blood Runner does. `draft-dflash2` takes a second, small model (`-md`) that guesses up to seven tokens at once. Unsloth offers one [next to the model file](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/MTP), and Blood Runner cannot use it. On this Mac it was not faster: its best times were 37.8 s for the questions and 23.8 s for the long text, against 35.2 s and 18.3 s with other setups (all with a context in 16 bits). The `ngram` kinds look for the same words earlier in the text.
- `--spec-draft-n-max` is the highest number of tokens that llama.cpp guesses at once.
- `-ub` is the highest number of tokens that it reads in one pass, 512 unless you say otherwise.
- `-t` is the number of threads on the processor. llama.cpp starts one for each of the five fastest cores of this Mac. Ten were a little slower: 38.6 s for the questions and 18.7 s for the long text, against 37.4 s and 18.3 s.
- `--ctx-checkpoints 0` keeps no copies of the model's state along a prompt. llama.cpp then reads a prompt in fewer pieces, and the first text comes a little sooner. But a request that shares only its beginning with the last one is then read again from the start. Blood Runner always keeps such copies.
- `--cache-type-k q8_0 --cache-type-v q8_0` keeps the context in 8 bits instead of 16. This is what attention keeps of the text. The model also has a running state, 63 MiB in 32 bits, which stays the same.
- `--moe-cache-mib` keeps the experts used most on the GPU and [fetches the others](https://github.com/ggml-org/llama.cpp/blob/b13792/docs/moe-cache.md), which is closest to what Blood Runner does. Beside the virtual machine it did not help: its best times were 97.1 s for the questions and 61.7 s for the long text, against 35.5 s and 19.5 s without it (all with a context in 16 bits). With the size that this version picks by itself (`--moe-cache-fit`), the guard stopped it every time while it started, also with the memory free.

Each time is the sum of 16 replies to questions, or of 2 replies about a long text. Most setups ran once, and where one ran more often, every run is there. A run counts as failed if it ended with an error or if the guard stopped it. [tuning.json](tuning.json) has the speeds and waits of all runs that came to their end, except the speeds of two early ones, and the reason if a run failed. Unsloth replaced the extra block of the model on 7 December, so a column tells which version of the file was used. 34 runs with the extra block also had `--spec-draft-cpu-moe` or `--spec-draft-ngl 0`. llama.cpp uses these [only for a separate draft model](https://github.com/ggml-org/llama.cpp/blob/b13792/common/speculative.cpp#L3224-L3249), so they count for the setup without them.

| Options | Questions | Long text |
| --- | ---: | ---: |
| none | 47.3 s | 22.1 s |
| `--cache-ram 0 --fit off -ngl all --load-mode none` | failed | failed |
| `--cache-ram 0 --fit-target 1024 --load-mode mlock --ctx-checkpoints 0 -ub 2048` | 41.8 s | 20.8 s |
| `--cache-ram 0 --fit-target 128 --load-mode mlock` | 37.4 s | 19.0 s |
| `--cache-ram 0 --fit-target 128 --load-mode mlock --cache-type-k q8_0 --cache-type-v q8_0` | 39.5 s | 17.4 s |
| `--cache-ram 0 --fit-target 128 --load-mode mlock --cache-type-k q8_0 --cache-type-v q8_0 --ctx-checkpoints 0` | 39.2 s | 17.5 s |
| `--cache-ram 0 --fit-target 128 --load-mode mlock --ctx-checkpoints 0` | 37.4 s | 18.3 s |
| `--cache-ram 0 --fit-target 128 --load-mode mlock --ctx-checkpoints 0 -t 10` | 38.6 s | 18.7 s |
| `--cache-ram 0 --fit-target 128 --load-mode mlock --spec-type ngram-map-k4v` | 37.4 s | 22.1 s |
| `--cache-ram 0 --fit-target 128 --load-mode mlock --spec-type ngram-map-k4v --cache-type-k q8_0 --cache-type-v q8_0` | failed | 17.2 s |
| `--cache-ram 0 --fit-target 512 --load-mode mlock --spec-type draft-dflash2 -md dflash-Qwen4-35B-A3B-Q4_K_M.gguf --spec-draft-n-max 3 -fa on` | 37.8 s | 23.8 s |
| `--cache-ram 0 --fit-target 512 --load-mode mlock --spec-type draft-mtp --spec-draft-n-max 3` | 35.2 s | 27.4 s |
| `--cache-ram 0 --fit-target 512 --load-mode mlock --spec-type draft-mtp --spec-draft-n-max 3 --cache-type-k q8_0 --cache-type-v q8_0 -ub 256` | 36.8 s | 24.1 s |
| `--cache-ram 0 --fit-target 512 --load-mode mlock --spec-type draft-mtp --spec-draft-n-max 3 -ub 256` | 35.5 s | 27.6 s |
| `--cache-ram 0 --fit-target 512 --load-mode mlock --spec-type ngram-map-k,draft-mtp --spec-draft-n-max 3` | failed | 35.4 s |
| `--cache-ram 0 --moe-cache-fit --no-repack` | failed | failed |

<details>
<summary>b13792 beside the virtual machine</summary>

| Options | Model file | Questions | Long text |
| --- | --- | ---: | ---: |
| none | earlier | 50.8 s | 26.9 s |
| `--cache-ram 0 --fit off -ngl all --load-mode none` | current | failed | failed |
| `--cache-ram 0 --fit off -ngl all -ncmoe 4 --load-mode mlock` | current | 39.1 s | failed |
| `--cache-ram 0 --fit off -ngl all -ncmoe 4 --spec-type draft-mtp --spec-draft-n-max 3` | current | 225.1 s | failed |
| `--cache-ram 0 --fit off -ngl all -ncmoe 5 --load-mode mlock --spec-type draft-mtp --spec-draft-n-max 3` | current | 37.0 s | failed |
| `--cache-ram 0 --fit off -ngl all -ncmoe 5 --spec-type draft-mtp --spec-draft-n-max 2` | current | 46.2 s | failed |
| `--cache-ram 0 --fit off -ngl all -ncmoe 5 --spec-type draft-mtp --spec-draft-n-max 3` | current | 47.3 s | failed |
| `--cache-ram 0 --fit off -ngl all -ncmoe 5 --spec-type draft-mtp --spec-draft-n-max 4` | current | 50.1 s | failed |
| `--cache-ram 0 --fit off -ngl all -ncmoe 5 -ot blk[.]40[.]ffn_.*_exps[.]weight$=CPU --spec-type draft-mtp --spec-draft-n-max 3` | current | 44.5 s | 51.0 s |
| `--cache-ram 0 --fit off -ngl all -ncmoe 6 --load-mode mlock --spec-type draft-mtp --spec-draft-n-max 3` | current | failed | failed |
| `--cache-ram 0 --fit off -ngl all -ncmoe 6 --spec-type draft-mtp --spec-draft-n-max 3` | current | 48.8 s | 54.9 s |
| `--cache-ram 0 --fit-target 1024 --load-mode none -ub 2048` | earlier | 42.8 s | failed |
| `--cache-ram 0 --fit-target 1024 --spec-type draft-mtp --spec-draft-n-max 1` | earlier | 39.5 s | 55.9 s |
| `--cache-ram 0 --fit-target 128` | earlier | 38.4 s | 25.3 s |
| `--cache-ram 0 --fit-target 128 --load-mode mlock` | current | 37.5 s | 19.5 s |
| `--cache-ram 0 --fit-target 128 --load-mode mlock --cache-type-k q8_0 --cache-type-v q8_0` | current | failed | 16.9 s |
| `--cache-ram 0 --fit-target 128 --load-mode mlock --cache-type-k q8_0 --cache-type-v q8_0 --ctx-checkpoints 0` | current | 37.4 s | 17.6 s |
| `--cache-ram 0 --fit-target 128 --load-mode mlock --ctx-checkpoints 0` | current | 37.6 s | 19.5 s |
| `--cache-ram 0 --fit-target 128 --load-mode mlock --no-repack` | current | failed | failed |
| `--cache-ram 0 --fit-target 128 --load-mode mlock --spec-type draft-dflash2 -md dflash-Qwen4-35B-A3B-Q4_K_M.gguf --spec-draft-n-max 7 -fa on` | current | 53.0 s | failed |
| `--cache-ram 0 --fit-target 128 --load-mode mlock --spec-type ngram-map-k` | current | 37.6 s | 20.5 s |
| `--cache-ram 0 --fit-target 128 --load-mode mlock --spec-type ngram-map-k --ctx-checkpoints 0` | current | 37.6 s | failed |
| `--cache-ram 0 --fit-target 128 --load-mode mlock --spec-type ngram-map-k4v` | current | 37.7 s | 19.8 s |
| `--cache-ram 0 --fit-target 128 --load-mode mlock --spec-type ngram-map-k4v --cache-type-k q8_0 --cache-type-v q8_0` | current | 39.6 s | 17.9 s |
| `--cache-ram 0 --fit-target 128 --load-mode none` | earlier | 39.1 s | 20.6 s |
| `--cache-ram 0 --fit-target 128 --load-mode none` | current | 38.6 s, 38.6 s, 48.0 s, 38.3 s | 20.6 s, 20.5 s, 21.6 s, 20.2 s |
| `--cache-ram 0 --fit-target 128 --load-mode none --act-type bf16` | current | 38.6 s | 20.7 s |
| `--cache-ram 0 --fit-target 128 --load-mode none --backend-sampling` | current | 40.4 s | 20.7 s |
| `--cache-ram 0 --fit-target 128 --load-mode none --cache-type-k q8_0 --cache-type-v q8_0` | current | 39.6 s | 19.8 s |
| `--cache-ram 0 --fit-target 128 --load-mode none --cache-type-k q8_0 --cache-type-v q8_0 --ctx-checkpoints 0` | current | 37.6 s | 17.8 s |
| `--cache-ram 0 --fit-target 128 --load-mode none --ctx-checkpoints 0` | current | 37.8 s, 39.8 s, 38.1 s | failed, 20.3 s, 20.5 s |
| `--cache-ram 0 --fit-target 128 --load-mode none --kv-offload-dir .work/kv` | current | 43.6 s | 23.1 s |
| `--cache-ram 0 --fit-target 128 --load-mode none --no-kv-offload` | current | 139.0 s | 80.6 s |
| `--cache-ram 0 --fit-target 128 --load-mode none --spec-type ngram-cache` | current | 46.8 s | 22.9 s |
| `--cache-ram 0 --fit-target 128 --load-mode none --spec-type ngram-map-k` | current | 38.7 s | 19.9 s |
| `--cache-ram 0 --fit-target 128 --load-mode none --spec-type ngram-map-k4v --cache-type-k q8_0 --cache-type-v q8_0` | current | 40.1 s | 17.9 s |
| `--cache-ram 0 --fit-target 128 --load-mode none --spec-type ngram-mod` | current | 39.3 s | 20.3 s |
| `--cache-ram 0 --fit-target 128 --load-mode none --spec-type ngram-simple` | current | 39.5 s | 20.7 s |
| `--cache-ram 0 --fit-target 128 --load-mode none -ub 256` | current | 37.8 s | failed |
| `--cache-ram 0 --fit-target 128 --spec-type draft-mtp --spec-draft-n-max 3` | current | 37.0 s | failed |
| `--cache-ram 0 --fit-target 2048 --load-mode none --spec-type draft-mtp --spec-draft-n-max 1` | earlier | failed | failed |
| `--cache-ram 0 --fit-target 256 --spec-type draft-mtp --spec-draft-n-max 3` | current | 39.9 s | 46.6 s |
| `--cache-ram 0 --fit-target 512 --load-mode mlock --spec-type draft-dflash2 -md dflash-Qwen4-35B-A3B-Q4_K_M.gguf --spec-draft-n-max 3 --spec-draft-p-min 0.5 -fa on` | current | 37.4 s | failed |
| `--cache-ram 0 --fit-target 512 --load-mode mlock --spec-type draft-dflash2 -md dflash-Qwen4-35B-A3B-Q4_K_M.gguf --spec-draft-n-max 3 -fa on` | current | 37.4 s | 26.5 s |
| `--cache-ram 0 --fit-target 512 --load-mode mlock --spec-type draft-dflash2 -md dflash-Qwen4-35B-A3B-Q4_K_M.gguf --spec-draft-n-max 7 --spec-draft-p-min 0.5 --spec-draft-ngl 0 -fa on` | current | 43.9 s | 24.9 s |
| `--cache-ram 0 --fit-target 512 --load-mode mlock --spec-type draft-dflash2 -md dflash-Qwen4-35B-A3B-Q4_K_M.gguf --spec-draft-n-max 7 --spec-draft-p-min 0.5 -fa on` | current | 38.5 s | 28.1 s |
| `--cache-ram 0 --fit-target 512 --load-mode mlock --spec-type draft-dflash2 -md dflash-Qwen4-35B-A3B-Q4_K_M.gguf --spec-draft-n-max 7 --spec-draft-p-min 0.8 -fa on` | current | 39.1 s | failed |
| `--cache-ram 0 --fit-target 512 --load-mode mlock --spec-type draft-dflash2 -md dflash-Qwen4-35B-A3B-Q4_K_M.gguf --spec-draft-n-max 7 -fa on` | current | 46.5 s | 23.8 s |
| `--cache-ram 0 --fit-target 512 --load-mode mlock --spec-type draft-dflash2 -md dflash-Qwen4-35B-A3B-Q8_0.gguf --spec-draft-n-max 7 --spec-draft-p-min 0.5 -fa on` | current | failed | failed |
| `--cache-ram 0 --fit-target 512 --load-mode mlock --spec-type draft-mtp --spec-draft-n-max 3` | current | 39.5 s, 37.0 s | failed, 28.9 s |
| `--cache-ram 0 --fit-target 512 --load-mode mlock --spec-type draft-mtp --spec-draft-n-max 3 --cache-type-k q8_0 --cache-type-v q8_0 -ub 256` | current | 37.7 s | 24.9 s |
| `--cache-ram 0 --fit-target 512 --load-mode mlock --spec-type draft-mtp --spec-draft-n-max 3 --ctx-checkpoints 0` | current | 39.1 s | failed |
| `--cache-ram 0 --fit-target 512 --load-mode mlock --spec-type draft-mtp --spec-draft-n-max 3 -ub 256` | current | 37.3 s | 35.7 s |
| `--cache-ram 0 --fit-target 512 --load-mode mlock --spec-type ngram-map-k,draft-dflash2 -md dflash-Qwen4-35B-A3B-Q4_K_M.gguf --spec-draft-n-max 7 --spec-draft-p-min 0.5 -fa on` | current | 38.0 s | 25.9 s |
| `--cache-ram 0 --fit-target 512 --load-mode mlock --spec-type ngram-map-k,draft-mtp --spec-draft-n-max 3` | current | 37.5 s | failed |
| `--cache-ram 0 --fit-target 512 --load-mode mlock --spec-type ngram-mod,draft-mtp --spec-draft-n-max 3` | current | 38.3 s | failed |
| `--cache-ram 0 --fit-target 512 --load-mode none` | earlier | 39.3 s | failed |
| `--cache-ram 0 --fit-target 512 --load-mode none --spec-type draft-mtp --spec-draft-n-max 3` | current | failed | failed |
| `--cache-ram 0 --fit-target 512 --load-mode none -ub 1024` | earlier | 40.3 s | 20.6 s |
| `--cache-ram 0 --fit-target 512 --spec-type draft-dflash2 -md dflash-Qwen4-35B-A3B-Q4_K_M.gguf --spec-draft-n-max 7 -fa on` | current | 55.4 s | 44.3 s |
| `--cache-ram 0 --fit-target 512 --spec-type draft-mtp --spec-draft-n-max 1` | earlier | 39.7 s | 41.9 s |
| `--cache-ram 0 --fit-target 512 --spec-type draft-mtp --spec-draft-n-max 1` | current | 40.0 s, 42.1 s | 43.4 s, 48.5 s |
| `--cache-ram 0 --fit-target 512 --spec-type draft-mtp --spec-draft-n-max 1 -ub 1024` | earlier | 42.8 s | 43.8 s |
| `--cache-ram 0 --fit-target 512 --spec-type draft-mtp --spec-draft-n-max 2` | current | 40.5 s, 41.4 s | 44.8 s, 49.9 s |
| `--cache-ram 0 --fit-target 512 --spec-type draft-mtp --spec-draft-n-max 3` | current | 39.3 s, 35.9 s, 38.9 s, 38.5 s, 37.3 s, 49.7 s, 36.4 s | 46.5 s, 40.6 s, 44.3 s, 47.3 s, 46.2 s, 52.9 s, 46.2 s |
| `--cache-ram 0 --fit-target 512 --spec-type draft-mtp --spec-draft-n-max 3 --ctx-checkpoints 0` | current | 40.7 s, 38.8 s, 42.5 s, 40.0 s | 43.4 s, 47.9 s, 47.3 s, 46.0 s |
| `--cache-ram 0 --fit-target 512 --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-ubatch 64` | current | 42.7 s | 49.0 s |
| `--cache-ram 0 --fit-target 512 --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.6` | current | 42.5 s | 45.4 s |
| `--cache-ram 0 --fit-target 512 --spec-type draft-mtp --spec-draft-n-max 3 -ub 256` | current | 35.5 s | 60.5 s |
| `--cache-ram 0 --fit-target 512 --spec-type draft-mtp --spec-draft-n-max 4` | current | 43.5 s | 52.5 s |
| `--cache-ram 0 --fit-target 768 --spec-type draft-mtp --spec-draft-n-max 1` | earlier | 43.5 s | 52.4 s |
| `--cache-ram 0 --moe-cache-fit --fit-target 2048 --no-repack` | current | failed | failed |
| `--cache-ram 0 --moe-cache-fit --no-repack` | current | failed | failed |
| `--cache-ram 0 -cmoe --no-repack --moe-cache-host-mib 2048 --moe-cache-mib 8192` | current | 97.1 s | 61.7 s |
| `--cache-ram 0 -cmoe --no-repack --moe-cache-mib 12288` | earlier | failed | not tried |
| `--cache-ram 0 -cmoe --no-repack --moe-cache-mib 8192` | current | 99.5 s | 62.2 s |

</details>

<details>
<summary>Earlier versions of llama.cpp</summary>

| Version | Build | Options | Questions | Long text |
| --- | --- | --- | ---: | ---: |
| b13747 | ready-made | none | 51.5 s | not tried |
| b13747 | ready-made | `--cache-ram 0 --fit-target 1024 --load-mode none --spec-type draft-mtp --spec-draft-n-max 1` | failed | failed |
| b13747 | for this chip | `--cache-ram 0 --fit-target 1024 --spec-type draft-mtp --spec-draft-n-max 1` | 47.2 s | 56.9 s |
| b13747 | ready-made | `--cache-ram 0 --fit-target 1024 --spec-type draft-mtp --spec-draft-n-max 1` | 41.1 s | 60.4 s |
| b13747 | ready-made | `--cache-ram 0 --fit-target 1024 --spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-n-ubatch 64` | 39.1 s | 55.1 s |
| b13747 | ready-made | `--cache-ram 0 --fit-target 1024 --spec-type draft-mtp --spec-draft-n-max 2` | 45.3 s | 57.0 s |
| b13747 | ready-made | `--cache-ram 0 --fit-target 1024 --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.6` | 55.6 s | 60.0 s |
| b13747 | for this chip | `--cache-ram 0 --fit-target 128` | 40.3 s | not tried |
| b13747 | ready-made | `--cache-ram 0 --fit-target 128` | 38.7 s | 25.5 s |
| b13747 | with KleidiAI | `--cache-ram 0 --fit-target 128` | 40.0 s | not tried |
| b13747 | for this chip | `--cache-ram 0 --fit-target 128 --backend-sampling` | 40.3 s | not tried |
| b13747 | for this chip | `--cache-ram 0 --fit-target 128 --load-mode none` | 38.6 s | not tried |
| b13747 | ready-made | `--cache-ram 0 --fit-target 128 --load-mode none` | not tried | 20.4 s |
| b13747 | ready-made | `--cache-ram 0 --fit-target 128 --load-mode none --spec-type draft-mtp --spec-draft-n-max 1` | 41.9 s | failed |
| b13747 | for this chip | `--cache-ram 0 --fit-target 128 --load-mode none -t 10` | 39.6 s | not tried |
| b13747 | with KleidiAI | `--cache-ram 0 --fit-target 128 --load-mode none -t 10` | 42.1 s | not tried |
| b13747 | for this chip | `--cache-ram 0 --fit-target 128 --load-mode none -tb 10` | not tried | 23.5 s |
| b13747 | ready-made | `--cache-ram 0 --fit-target 128 --no-op-offload` | not tried | 25.1 s |
| b13747 | for this chip | `--cache-ram 0 --fit-target 128 --no-repack` | failed | not tried |
| b13747 | for this chip | `--cache-ram 0 --fit-target 128 --poll 100 --prio 2` | 39.6 s | not tried |
| b13747 | ready-made | `--cache-ram 0 --fit-target 128 --spec-type draft-mtp --spec-draft-n-max 1` | 43.1 s | failed |
| b13747 | for this chip | `--cache-ram 0 --fit-target 128 -t 10` | 40.6 s | not tried |
| b13747 | for this chip | `--cache-ram 0 --fit-target 128 -t 15` | 43.2 s | not tried |
| b13747 | for this chip | `--cache-ram 0 --fit-target 128 -tb 15` | not tried | 32.0 s |
| b13747 | with KleidiAI | `--cache-ram 0 --fit-target 128 -tb 15` | not tried | 29.7 s |
| b13747 | ready-made | `--cache-ram 0 --fit-target 128 -ub 1024` | not tried | 22.3 s |
| b13747 | ready-made | `--cache-ram 0 --fit-target 128 -ub 2048` | not tried | 25.7 s |
| b13747 | for this chip | `--cache-ram 0 --fit-target 512` | 42.1 s | not tried |
| b13747 | ready-made | `--cache-ram 0 --fit-target 512` | not tried | 20.9 s |
| b13747 | ready-made | `--cache-ram 0 --fit-target 512 --spec-type draft-mtp --spec-draft-n-max 1` | 40.5 s | 40.4 s |
| b13747 | ready-made | `--cache-ram 0 --fit-target 512 --spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-n-ubatch 64` | 41.7 s | 48.6 s |
| b13747 | for this chip | `--cache-ram 0 --fit-target 64` | 39.0 s | not tried |
| b13747 | for this chip | `--cache-ram 0 --moe-cache-fit` | 40.6 s | not tried |
| b13747 | ready-made | `--cache-ram 0 --moe-cache-fit` | not tried | 30.4 s |
| b13747 | ready-made | `--cache-ram 0 --moe-cache-fit --spec-type draft-mtp --spec-draft-n-max 1` | 50.2 s | 56.9 s |
| b13789 | for this chip | `--cache-ram 0 --fit-target 128 --load-mode none` | 37.7 s | 20.5 s |
| b13789 | for this chip | `--cache-ram 0 --fit-target 128 --load-mode none --no-repack` | failed | failed |
| b13789 | for this chip | `--cache-ram 0 --fit-target 128 --load-mode none -ub 1024` | 38.5 s | failed |
| b13789 | for this chip | `--cache-ram 0 --fit-target 128 --load-mode none -ub 2048` | 40.4 s | 25.2 s |
| b13789 | for this chip | `--cache-ram 0 --fit-target 512 --no-repack --spec-type draft-mtp --spec-draft-n-max 1` | 49.4 s | 61.0 s |
| b13789 | for this chip | `--cache-ram 0 --fit-target 512 --spec-type draft-mtp --spec-draft-n-max 1` | 43.8 s | 48.3 s |
| b13789 | for this chip | `--cache-ram 0 -ncmoe 12 --no-repack --moe-cache-cpu-share 0.95 --moe-cache-mib 3300` | failed | not tried |
| b13789 | for this chip | `--cache-ram 0 -ncmoe 8 --no-repack --moe-cache-cpu-share 0.95 --moe-cache-mib 1600` | 222.9 s | failed |
| b13789 | for this chip | `--cache-ram 0 -ncmoe 8 --no-repack --moe-cache-mib 1600` | 115.7 s | failed |

</details>

## Do both write the same text?

Both always take the most likely token, but each rounds a little differently, and a small difference can also pick another expert. Where two tokens are close, that decides, and the rest of the text goes another way. Blood Runner has 3 to 5 of the 16 first replies in common with llama.cpp to the last character, depending on llama.cpp's setup. Two setups of llama.cpp have 3 to 11 in common with each other. Blood Runner ran without guesses in the test beside the virtual machine, and wrote the same text as with them.

After the test beside the virtual machine, llama.cpp answered the 16 questions once more and said how likely it found each word. The table shows where 13 of these repeated replies part from Blood Runner's.

| Question | Characters before the token that differs | llama.cpp wrote | Blood Runner wrote |
| --- | ---: | --- | --- |
| writing 81 | 225 | ` tree` (44.9%) | ` trees` (41.3%) |
| writing 82 | 98 | ` email` (53.3%) | ` message` (41.2%) |
| roleplay 91 | 52 | `,` (52.3%) | ` so` (47.7%) |
| roleplay 92 | 25 | ` pity` (37.0%) | ` disgust` (26.7%) |
| reasoning 101 | 0 | `##` (47.5%) | `#` (19.0%) |
| reasoning 102 | 18 | ` setup` (40.2%) | ` r` (23.1%) |
| math 111 | 1 | ` Area` (53.2%) | ` Finding` (46.4%) |
| coding 121 | 928 | `\n` (43.2%) | ` using` (41.5%) |
| coding 122 | 140 | ` F` (77.2%) | ` Fibonacci` (21.1%) |
| stem 141 | 557 | ` When` (35.5%) | ` Only` (35.1%) |
| stem 142 | 48 | ` What` (29.7%) | ` Setting` (27.3%) |
| humanities 151 | 1 | ` Cor` (55.8%) | ` Economic` (32.7%) |
| humanities 152 | 23 | ` touches` (41.4%) | ` sits` (36.6%) |

How much does rounding change in each of them? Both read the same parts of an encyclopedia, of this project's README and of its source code. In 2,044 places, the token that they found most likely was compared with that of a slow version of Blood Runner, which computes everything with 32-bit numbers. Blood Runner had the same one in 95.9% of the places, and llama.cpp in 95.8%. Blood Runner still kept its context in 32 bits then. [Four bits](#the-current-version) round a little more.

## A small model

Qwen3 0.6B in Unsloth's Q4_K_M version, the file that [get-qwen3.sh](../tools/get-qwen3.sh) downloads, fits in memory many times over and has no experts. llama.cpp ran with its usual settings, with guesses from the text so far (`--spec-type ngram-cache`), and in the four setups that the rule above gives for this model, out of 15 tries: `--samplers top_k --top-k 1`, `--cache-ram 0`, `-ub 2048` and `--ctx-checkpoints 0`. Each row shows the best of these. The last column has the setup of llama.cpp with a context in 8 bits, which takes less memory and rounds more. Blood Runner keeps 16 bits for this model. The virtual machine ran beside this test.

| | Blood Runner | llama.cpp | Its best setup | llama.cpp, context in 8 bits |
| --- | ---: | ---: | --- | ---: |
| Tokens per second, questions | 471 | 357 | top-k 1 | 306 |
| First text, new question | 11 ms | 13 ms | no copies of prompts | 16 ms |
| First text, follow-up to a question | 23 ms | 28 ms | no copies of prompts | 29 ms |
| Tokens per second, long texts | 228 | 199 | top-k 1 | 219 |
| First text, 976 tokens | 71 ms | 85 ms | guesses | 90 ms |
| First text, 3,105 tokens | 0.27 s | 0.36 s | no copies of prompts | 0.39 s |
| First text, 8,877 tokens | 1.16 s | 1.72 s | no copies of prompts | 1.83 s |
| First text, 24,061 tokens | 5.80 s | 9.71 s | no copies of prompts | 10.3 s |
| First text, follow-up to a long text | 23 ms | 48 ms | guesses | 47 ms |

[All numbers](#qwen3-06b) has the setups apart. Guesses from the text help where a reply repeats what came before. With them, llama.cpp wrote 6 of the 32 replies to questions faster than Blood Runner, at most 1.8 times as fast. Blood Runner only guesses with Qwen4.

Here, Blood Runner has 6 to 11 of the 16 first replies in common with llama.cpp to the last character, depending on llama.cpp's setup. Two setups of llama.cpp have 5 to 16 in common with each other. The table has the 5 places where a repeated reply of llama.cpp parts from Blood Runner's.

| Question | Characters before the token that differs | llama.cpp wrote | Blood Runner wrote |
| --- | ---: | --- | --- |
| writing 81 | 63 | `H` (31.1%) | `As` (31.0%) |
| roleplay 91 | 452 | ` I` (15.7%) | ` It` (15.6%) |
| coding 121 | 856 | `#` (27.9%) | `top` (27.8%) |
| stem 142 | 1,078 | ` law` (12.6%) | ` (` (12.5%) |
| humanities 151 | 701 | ` this` (20.2%) | ` **` (20.1%) |

## With less free memory

This Mac usually runs a Linux virtual machine, which holds about 4.7 GB of the memory. The same test ran beside it on the same day, a few hours earlier:

| | Blood Runner | llama.cpp | Its best setup | llama.cpp, context in 8 bits |
| --- | ---: | ---: | --- | ---: |
| Tokens per second, questions | 101 | 65 | 3 guesses, batches of 256 | 67 |
| First text, new question | 0.13 s | 0.16 s | no guesses, no checkpoints | 0.16 s |
| First text, follow-up to a question | 0.10 s | 0.13 s | no guesses, no checkpoints | 0.14 s |
| Tokens per second, long texts | 74 | 53 | no guesses, no checkpoints (3 of 4 runs) | 55 |
| First text, 1,011 tokens | 0.91 s | 1.41 s | no guesses (3 of 5 runs) | 1.44 s |
| First text, 3,174 tokens | 2.43 s | 4.84 s | no guesses (3 of 5 runs) | 4.34 s |
| First text, 9,055 tokens | 7.28 s | 13.9 s | no guesses, no checkpoints (3 of 4 runs) | 13.3 s |
| First text, 25,030 tokens | 25.9 s | 42.4 s | no guesses, no checkpoints (3 of 4 runs) | 40.6 s |
| First text, follow-up to a long text | 0.17 s | 0.18 s | no guesses, no checkpoints (3 of 4 runs) | 0.16 s |

Beside the virtual machine, Blood Runner wrote 1 to 3% faster, and its first text came up to 4% sooner. llama.cpp wrote 2 to 4% slower, and its first text came up to 12% later. With a context in 8 bits, it wrote 1 to 4% slower, and its first text came 1 to 14% later. Blood Runner holds the same number of experts in both tests, so its difference shows how much two sessions can vary.

In the three rounds, the same guard ended eight of llama.cpp's 30 runs and none of Blood Runner's 12. One more of llama.cpp's ended with a compute error. What had failed ran again, until each setup had three complete runs of both tests. Two of the setups with a context in 8 bits joined only after the three rounds. In all, 12 of llama.cpp's 54 runs failed. The numbers are the medians of the complete runs. Outside these tests, the guard once stopped Blood Runner, too: an older build, while it started a few minutes after the virtual machine had. [This result file](qwen4-35b-virtual-machine.json) has all runs of the test and names the ones that were stopped.

## The current version

Since the comparison, Blood Runner has kept Qwen4's context in [four bits](../docs/how-it-works.md#long-contexts) instead of 32. The smaller context leaves more memory for the experts. On 30 December 2026, the current version (commit `d9f891d`) and the version from the comparison took turns with the same two tests, three rounds each. The virtual machine and an idle Blood Runner server ran beside them. llama.cpp did not take part.

| | Current version | Version from the comparison |
| --- | ---: | ---: |
| Tokens per second, questions | 102 | 101 |
| First text, new question | 0.13 s | 0.13 s |
| First text, follow-up to a question | 0.09 s | 0.10 s |
| Tokens per second, long texts | 87 | 74 |
| First text, 1,011 tokens | 0.77 s | 0.92 s |
| First text, 3,174 tokens | 2.46 s | 2.41 s |
| First text, 9,055 tokens | 7.05 s | 7.16 s |
| First text, 25,030 tokens | 20.0 s | 25.1 s |
| First text, follow-up to a long text | 0.12 s | 0.18 s |

All 12 runs finished. [This result file](qwen4-35b-current.json) has every reply with its times.

The questions ran with a context of 8,192 tokens, which takes little memory in either version. With a longer context, newer code also writes replies to questions faster. The next table is from another test on the same day, with other prompts. A later version of 29 December and newer code took turns beside the virtual machine, two rounds each:

| Version | `--ctx` | Tokens per second, questions | First text, 24,959 tokens |
| --- | ---: | ---: | ---: |
| 29 December (commit `ecf1b98`), 32 bits | 32768 | 85 | 25.1 s |
| 30 December (commit `0d29f5c`), four bits | 32768 | 93 | 19.8 s |
| 30 December (commit `0d29f5c`), four bits | 65536 | 91 | 19.9 s |

With a context in four bits, Qwen4 is a little less accurate. In 12 texts of 30,000 tokens, which were books, code, documentation and chats, its average loss rose by 0.0025 (95% range 0.0014 to 0.0037). In other words, the chance that it gave to the right next token was 99.75% of the one with 32 bits.

## What these numbers do not tell

- **They come from one Mac that is a little too small for the model.** llama.cpp estimates that it needs 19,667 MiB to run all of it on the GPU with a context of 32,768 tokens. On this Mac, Metal recommends 18,186 MiB at most. When it had to put everything there anyway (`--fit off -ngl all`), no run came to its end. Blood Runner was tuned for this case. With more memory, or with a higher limit, which an administrator can set (`iogpu.wired_limit_mb`), llama.cpp can keep the whole model on the GPU. The difference may then be smaller, or llama.cpp may be faster. Neither was measured.
- **They come from one version of one large model and from one client.** llama.cpp can answer several clients at once, and Blood Runner cannot.
- **Guessing depends on the text.** A guess is right more often in code and lists than in a poem. That holds for both programs.
- **The author of Blood Runner made this comparison.** Run it yourself if the result matters to you.

## Run it yourself

This runs all setups of the comparison in three rounds, and does not repeat a run that fails. It takes more than an hour. For Blood Runner, expect numbers like those of [the current version](#the-current-version). Quit other apps first. Get llama.cpp from its [releases](https://github.com/ggml-org/llama.cpp/releases/tag/b13792) and unpack it in the folder of Blood Runner.

```sh
python3 tools/compare.py run --model ~/Models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --out my-numbers.json \
  --setup "Blood Runner=./blood-runner" \
  --setup "llama.cpp, no guesses, no checkpoints=llama-b13792/llama-server --cache-ram 0 --ctx-checkpoints 0 --fit-target 128 --load-mode mlock" \
  --setup "llama.cpp, 3 guesses, batches of 256=llama-b13792/llama-server --cache-ram 0 --fit-target 512 --load-mode mlock --spec-draft-n-max 3 --spec-type draft-mtp -ub 256" \
  --setup "llama.cpp, context in 8 bits, locked, no checkpoints=llama-b13792/llama-server --cache-ram 0 --cache-type-k q8_0 --cache-type-v q8_0 --ctx-checkpoints 0 --fit-target 128 --load-mode mlock" \
  --setup "llama.cpp, context in 8 bits, locked=llama-b13792/llama-server --cache-ram 0 --cache-type-k q8_0 --cache-type-v q8_0 --fit-target 128 --load-mode mlock" \
  --setup "llama.cpp, context in 8 bits, locked, 3 guesses, batches of 256=llama-b13792/llama-server --cache-ram 0 --cache-type-k q8_0 --cache-type-v q8_0 --fit-target 512 --load-mode mlock --spec-draft-n-max 3 --spec-type draft-mtp -ub 256"
```

compare.py does not watch the memory. The guard here was a script of its own. Once a second it read the level of macOS's memory warning and the swap in use, and it stopped the server at level 4, the highest, or above 8 GB of swap. In the comparison, the level was always the reason. This loop in a second Terminal window, started after compare.py, watches the level and stops only the servers of compare.py:

```sh
test=$(pgrep -d, -f 'compare.py run'); while sleep 1; do [ "$(sysctl -n kern.memorystatus_vm_pressure_level)" = 4 ] && pkill -9 -P "$test" 'llama-server|blood-runner'; done
```

## All numbers

### Qwen4 35B

- Blood Runner: `./blood-runner`
- llama.cpp, no guesses, no checkpoints: `llama-b13792/llama-server --cache-ram 0 --ctx-checkpoints 0 --fit-target 128 --load-mode mlock`
- llama.cpp, 3 guesses, batches of 256: `llama-b13792/llama-server --cache-ram 0 --fit-target 512 --load-mode mlock --spec-draft-n-max 3 --spec-type draft-mtp -ub 256`
- llama.cpp, context in 8 bits, locked, no checkpoints: `llama-b13792/llama-server --cache-ram 0 --cache-type-k q8_0 --cache-type-v q8_0 --ctx-checkpoints 0 --fit-target 128 --load-mode mlock`
- llama.cpp, context in 8 bits, locked: `llama-b13792/llama-server --cache-ram 0 --cache-type-k q8_0 --cache-type-v q8_0 --fit-target 128 --load-mode mlock`
- llama.cpp, context in 8 bits, locked, 3 guesses, batches of 256: `llama-b13792/llama-server --cache-ram 0 --cache-type-k q8_0 --cache-type-v q8_0 --fit-target 512 --load-mode mlock --spec-draft-n-max 3 --spec-type draft-mtp -ub 256`

#### questions: up to 256 tokens per reply

llama.cpp, context in 8 bits, locked failed in round 1: the guard stopped the server: macOS's memory warning was at its highest level

| Setup | First text, 37 to 226 tokens | First text, follow-up | Tokens per second | In single rounds |
| --- | ---: | ---: | ---: | ---: |
| llama.cpp, no guesses, no checkpoints | 0.16 s | 0.13 s | 57.6 | 57.5 to 57.7 |
| llama.cpp, 3 guesses, batches of 256 | 0.28 s | 0.24 s | 68.2 | 64.0 to 68.8 |
| llama.cpp, context in 8 bits, locked, no checkpoints | 0.15 s | 0.13 s | 57.8 | 57.8 to 57.9 |
| llama.cpp, context in 8 bits, locked, 3 guesses, batches of 256 | 0.24 s | 0.23 s | 70.2 | 68.2 to 70.6 |
| llama.cpp, context in 8 bits, locked | 0.18 s | 0.18 s | 57.8 | 57.7 to 57.8 |
| Blood Runner | 0.14 s | 0.10 s | 98.9 | 97.7 to 99.5 |

| Reply by reply | Writing speed | Wait for the first text |
| --- | ---: | ---: |
| Blood Runner / llama.cpp, no guesses, no checkpoints | 1.72 (1.31 to 1.90) | 0.79 (0.62 to 1.94) |
| Blood Runner / llama.cpp, 3 guesses, batches of 256 | 1.46 (1.08 to 1.87) | 0.47 (0.36 to 1.15) |
| Blood Runner / llama.cpp, context in 8 bits, locked, no checkpoints | 1.73 (1.31 to 1.90) | 0.81 (0.45 to 1.24) |
| Blood Runner / llama.cpp, context in 8 bits, locked, 3 guesses, batches of 256 | 1.43 (1.04 to 1.90) | 0.50 (0.16 to 1.22) |
| Blood Runner / llama.cpp, context in 8 bits, locked | 1.73 (1.30 to 1.90) | 0.64 (0.28 to 1.75) |
| Blood Runner / the best of these for each reply | 1.34 (1.04 to 1.75) | 0.82 (0.63 to 1.94) |

| Work | New tokens in a follow-up | Tokens written | Pieces of text |
| --- | ---: | ---: | ---: |
| llama.cpp, no guesses, no checkpoints | 28 (19 to 56) | 19,203 | 19,167 |
| llama.cpp, 3 guesses, batches of 256 | 28 (18 to 56) | 19,032 | 18,990 |
| llama.cpp, context in 8 bits, locked, no checkpoints | 28 (18 to 56) | 19,242 | 19,203 |
| llama.cpp, context in 8 bits, locked, 3 guesses, batches of 256 | 28 (19 to 284) | 18,768 | 18,708 |
| llama.cpp, context in 8 bits, locked | 28 (19 to 56) | 18,705 | 18,666 |
| Blood Runner | 28 (18 to 314) | 19,200 | 19,164 |

#### documents: up to 128 tokens per reply

llama.cpp, 3 guesses, batches of 256 failed in round 3: the guard stopped the server: macOS's memory warning was at its highest level

llama.cpp, 3 guesses, batches of 256 failed in round 4: the guard stopped the server: macOS's memory warning was at its highest level

| Setup | First text, 1,011 tokens | First text, 3,174 tokens | First text, 9,055 tokens | First text, 25,030 tokens | First text, follow-up | Tokens per second | In single rounds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| llama.cpp, no guesses, no checkpoints | 1.37 s | 4.39 s | 12.77 s | 40.67 s | 0.16 s | 54.2 | 44.0 to 54.4 |
| llama.cpp, 3 guesses, batches of 256 | 3.01 s | 13.77 s | 31.01 s | 94.69 s | 0.44 s | 48.6 | 42.6 to 51.8 |
| llama.cpp, context in 8 bits, locked, no checkpoints | 1.26 s | 4.29 s | 12.83 s | 39.89 s | 0.15 s | 55.1 | 55.0 to 55.2 |
| llama.cpp, context in 8 bits, locked | 1.32 s | 4.31 s | 12.90 s | 39.48 s | 0.21 s | 54.8 | 54.5 to 55.0 |
| llama.cpp, context in 8 bits, locked, 3 guesses, batches of 256 | 2.10 s | 7.28 s | 21.83 s | 61.08 s | 0.31 s | 54.7 | 54.8 to 55.1 |
| Blood Runner | 0.92 s | 2.51 s | 7.48 s | 25.95 s | 0.17 s | 72.9 | 71.7 to 74.8 |

| Reply by reply | Writing speed | Wait for the first text |
| --- | ---: | ---: |
| Blood Runner / llama.cpp, no guesses, no checkpoints | 1.35 (1.32 to 1.52) | 0.83 (0.57 to 1.11) |
| Blood Runner / llama.cpp, 3 guesses, batches of 256 | 1.52 (1.20 to 1.97) | 0.29 (0.18 to 0.43) |
| Blood Runner / llama.cpp, context in 8 bits, locked, no checkpoints | 1.32 (1.29 to 1.49) | 0.87 (0.58 to 1.18) |
| Blood Runner / llama.cpp, context in 8 bits, locked | 1.33 (1.30 to 1.49) | 0.70 (0.58 to 0.87) |
| Blood Runner / llama.cpp, context in 8 bits, locked, 3 guesses, batches of 256 | 1.37 (1.03 to 1.55) | 0.46 (0.34 to 0.57) |
| Blood Runner / the best of these for each reply | 1.31 (1.03 to 1.49) | 0.87 (0.58 to 1.18) |

| Work | New tokens in a follow-up | Tokens written | Pieces of text |
| --- | ---: | ---: | ---: |
| llama.cpp, no guesses, no checkpoints | 26 (26 to 26) | 3,072 | 3,072 |
| llama.cpp, 3 guesses, batches of 256 | 26 (26 to 26) | 3,000 | 3,000 |
| llama.cpp, context in 8 bits, locked, no checkpoints | 26 (26 to 26) | 3,072 | 3,072 |
| llama.cpp, context in 8 bits, locked | 26 (26 to 26) | 3,021 | 3,021 |
| llama.cpp, context in 8 bits, locked, 3 guesses, batches of 256 | 26 (26 to 26) | 3,039 | 3,039 |
| Blood Runner | 26 (26 to 26) | 3,072 | 3,072 |

<details>
<summary>Qwen4 35B beside the virtual machine</summary>

- Blood Runner: `./blood-runner`
- Blood Runner, no guesses: `./blood-runner --no-draft`
- llama.cpp, no guesses, no checkpoints: `llama-b13792/llama-server --cache-ram 0 --ctx-checkpoints 0 --fit-target 128 --load-mode mlock`
- llama.cpp, no guesses: `llama-b13792/llama-server --cache-ram 0 --fit-target 128 --load-mode mlock`
- llama.cpp, 3 guesses, batches of 256: `llama-b13792/llama-server --cache-ram 0 --fit-target 512 --load-mode mlock --spec-draft-n-max 3 --spec-type draft-mtp -ub 256`
- llama.cpp, text guesses: `llama-b13792/llama-server --cache-ram 0 --fit-target 128 --load-mode mlock --spec-type ngram-map-k4v`
- llama.cpp, context in 8 bits: `llama-b13792/llama-server --cache-ram 0 --fit-target 128 --load-mode mlock --cache-type-k q8_0 --cache-type-v q8_0`
- llama.cpp, context in 8 bits, locked, no checkpoints: `llama-b13792/llama-server --cache-ram 0 --cache-type-k q8_0 --cache-type-v q8_0 --ctx-checkpoints 0 --fit-target 128 --load-mode mlock`
- llama.cpp, context in 8 bits, locked, 3 guesses, batches of 256: `llama-b13792/llama-server --cache-ram 0 --cache-type-k q8_0 --cache-type-v q8_0 --fit-target 512 --load-mode mlock --spec-draft-n-max 3 --spec-type draft-mtp -ub 256`

#### questions: up to 256 tokens per reply

llama.cpp, text guesses failed in round 1: the guard stopped the server: macOS's memory warning was at its highest level

llama.cpp, context in 8 bits failed in round 1: {'code': 500, 'message': 'Compute error.', 'type': 'server_error'}. End of its log: recreate the backend to recover 0.21.207.654 E graph_compute: ggml_backend_sched_graph_compute_async failed with err

llama.cpp, context in 8 bits failed in round 2: the guard stopped the server: macOS's memory warning was at its highest level

llama.cpp, context in 8 bits failed in round 3: the guard stopped the server: macOS's memory warning was at its highest level

llama.cpp, text guesses failed in round 4: the guard stopped the server: macOS's memory warning was at its highest level

llama.cpp, context in 8 bits failed in round 4: the guard stopped the server: macOS's memory warning was at its highest level

| Setup | First text, 37 to 226 tokens | First text, follow-up | Tokens per second | In single rounds |
| --- | ---: | ---: | ---: | ---: |
| Blood Runner | 0.13 s | 0.10 s | 101.5 | 101.0 to 101.5 |
| Blood Runner, no guesses | 0.13 s | 0.10 s | 76.7 | 76.6 to 77.2 |
| llama.cpp, no guesses, no checkpoints | 0.16 s | 0.13 s | 57.5 | 57.2 to 57.6 |
| llama.cpp, no guesses | 0.19 s | 0.19 s | 57.5 | 57.5 to 57.5 |
| llama.cpp, 3 guesses, batches of 256 | 0.29 s | 0.26 s | 65.4 | 65.3 to 65.8 |
| llama.cpp, text guesses | 0.20 s | 0.19 s | 56.9 | 55.4 to 57.3 |
| llama.cpp, context in 8 bits | 0.19 s | 0.19 s | 57.7 | 57.1 to 57.9 |
| llama.cpp, context in 8 bits, locked, no checkpoints | 0.16 s | 0.14 s | 57.7 | 56.8 to 57.8 |
| llama.cpp, context in 8 bits, locked, 3 guesses, batches of 256 | 0.27 s | 0.27 s | 67.2 | 66.0 to 68.4 |

| Reply by reply | Writing speed | Wait for the first text |
| --- | ---: | ---: |
| Blood Runner / llama.cpp, no guesses, no checkpoints | 1.78 (1.36 to 1.95) | 0.76 (0.62 to 1.80) |
| Blood Runner / llama.cpp, no guesses | 1.78 (1.35 to 1.94) | 0.62 (0.45 to 1.55) |
| Blood Runner / llama.cpp, 3 guesses, batches of 256 | 1.52 (1.17 to 2.02) | 0.44 (0.30 to 1.03) |
| Blood Runner / llama.cpp, text guesses | 1.79 (1.35 to 2.04) | 0.59 (0.40 to 1.58) |
| Blood Runner / llama.cpp, context in 8 bits | 1.77 (1.33 to 1.96) | 0.60 (0.45 to 1.31) |
| Blood Runner / llama.cpp, context in 8 bits, locked, no checkpoints | 1.78 (1.33 to 1.94) | 0.75 (0.60 to 1.64) |
| Blood Runner / llama.cpp, context in 8 bits, locked, 3 guesses, batches of 256 | 1.57 (1.15 to 2.05) | 0.43 (0.13 to 0.99) |
| Blood Runner / the best of these for each reply | 1.37 (1.15 to 1.80) | 0.78 (0.62 to 1.80) |
| Blood Runner, no guesses / llama.cpp, no guesses, no checkpoints | 1.33 (1.23 to 1.38) | 0.76 (0.68 to 1.69) |
| Blood Runner, no guesses / llama.cpp, no guesses | 1.33 (1.22 to 1.39) | 0.62 (0.47 to 1.29) |
| Blood Runner, no guesses / llama.cpp, 3 guesses, batches of 256 | 1.15 (0.83 to 1.64) | 0.44 (0.32 to 0.82) |
| Blood Runner, no guesses / llama.cpp, text guesses | 1.35 (1.18 to 1.49) | 0.60 (0.42 to 1.25) |
| Blood Runner, no guesses / llama.cpp, context in 8 bits | 1.34 (1.21 to 1.38) | 0.61 (0.48 to 1.34) |
| Blood Runner, no guesses / llama.cpp, context in 8 bits, locked, no checkpoints | 1.34 (1.21 to 1.46) | 0.75 (0.58 to 1.68) |
| Blood Runner, no guesses / llama.cpp, context in 8 bits, locked, 3 guesses, batches of 256 | 1.14 (0.82 to 1.76) | 0.44 (0.13 to 0.91) |
| Blood Runner, no guesses / the best of these for each reply | 1.11 (0.82 to 1.36) | 0.78 (0.68 to 1.69) |

| Work | New tokens in a follow-up | Tokens written | Pieces of text |
| --- | ---: | ---: | ---: |
| Blood Runner | 28 (18 to 314) | 19,200 | 19,164 |
| Blood Runner, no guesses | 28 (18 to 314) | 19,200 | 19,164 |
| llama.cpp, no guesses, no checkpoints | 28 (19 to 56) | 19,203 | 19,167 |
| llama.cpp, no guesses | 28 (18 to 56) | 19,200 | 19,167 |
| llama.cpp, 3 guesses, batches of 256 | 28 (18 to 56) | 19,032 | 18,990 |
| llama.cpp, text guesses | 28 (18 to 56) | 19,200 | 19,167 |
| llama.cpp, context in 8 bits | 28 (19 to 56) | 18,705 | 18,666 |
| llama.cpp, context in 8 bits, locked, no checkpoints | 28 (18 to 56) | 19,242 | 19,203 |
| llama.cpp, context in 8 bits, locked, 3 guesses, batches of 256 | 28 (19 to 284) | 18,768 | 18,708 |

#### documents: up to 128 tokens per reply

llama.cpp, no guesses failed in round 1: the guard stopped the server: macOS's memory warning was at its highest level

llama.cpp, no guesses, no checkpoints failed in round 2: the guard stopped the server: macOS's memory warning was at its highest level

llama.cpp, no guesses failed in round 2: the guard stopped the server: macOS's memory warning was at its highest level

llama.cpp, 3 guesses, batches of 256 failed in round 2: the guard stopped the server: macOS's memory warning was at its highest level

llama.cpp, 3 guesses, batches of 256 failed in round 3: the guard stopped the server: macOS's memory warning was at its highest level

llama.cpp, context in 8 bits, locked, no checkpoints failed in round 8: the guard stopped the server: macOS's memory warning was at its highest level

| Setup | First text, 1,011 tokens | First text, 3,174 tokens | First text, 9,055 tokens | First text, 25,030 tokens | First text, follow-up | Tokens per second | In single rounds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood Runner | 0.91 s | 2.43 s | 7.28 s | 25.86 s | 0.17 s | 73.7 | 73.5 to 73.9 |
| Blood Runner, no guesses | 0.82 s | 2.40 s | 7.17 s | 25.70 s | 0.15 s | 62.3 | 62.2 to 62.5 |
| llama.cpp, no guesses, no checkpoints | 1.43 s | 4.86 s | 13.88 s | 42.44 s | 0.18 s | 53.3 | 51.8 to 53.6 |
| llama.cpp, 3 guesses, batches of 256 | 3.11 s | 11.74 s | 25.62 s | 86.17 s | 0.51 s | 47.4 | 47.4 to 51.0 |
| llama.cpp, text guesses | 1.88 s | 5.28 s | 14.56 s | 43.43 s | 0.24 s | 52.5 | 51.1 to 53.0 |
| llama.cpp, context in 8 bits | 1.44 s | 4.47 s | 13.26 s | 40.65 s | 0.23 s | 54.3 | 54.0 to 54.6 |
| llama.cpp, no guesses | 1.41 s | 4.84 s | 14.17 s | 44.23 s | 0.24 s | 52.5 | 51.5 to 52.7 |
| llama.cpp, context in 8 bits, locked, 3 guesses, batches of 256 | 2.53 s | 8.03 s | 23.07 s | 70.75 s | 0.35 s | 52.8 | 51.7 to 54.0 |
| llama.cpp, context in 8 bits, locked, no checkpoints | 1.48 s | 4.34 s | 13.33 s | 41.53 s | 0.16 s | 54.7 | 54.4 to 54.8 |

| Reply by reply | Writing speed | Wait for the first text |
| --- | ---: | ---: |
| Blood Runner / llama.cpp, no guesses, no checkpoints | 1.40 (1.35 to 1.52) | 0.78 (0.50 to 1.04) |
| Blood Runner / llama.cpp, 3 guesses, batches of 256 | 1.58 (1.21 to 1.75) | 0.30 (0.21 to 0.44) |
| Blood Runner / llama.cpp, text guesses | 1.42 (1.39 to 1.56) | 0.58 (0.46 to 0.78) |
| Blood Runner / llama.cpp, context in 8 bits | 1.37 (1.32 to 1.52) | 0.63 (0.54 to 0.78) |
| Blood Runner / llama.cpp, no guesses | 1.41 (1.38 to 1.54) | 0.61 (0.50 to 0.73) |
| Blood Runner / llama.cpp, context in 8 bits, locked, 3 guesses, batches of 256 | 1.43 (1.13 to 1.56) | 0.39 (0.30 to 0.51) |
| Blood Runner / llama.cpp, context in 8 bits, locked, no checkpoints | 1.34 (1.31 to 1.50) | 0.80 (0.55 to 1.12) |
| Blood Runner / the best of these for each reply | 1.32 (1.13 to 1.50) | 0.83 (0.55 to 1.12) |
| Blood Runner, no guesses / llama.cpp, no guesses, no checkpoints | 1.17 (1.14 to 1.24) | 0.73 (0.49 to 0.98) |
| Blood Runner, no guesses / llama.cpp, 3 guesses, batches of 256 | 1.35 (1.00 to 1.48) | 0.29 (0.20 to 0.39) |
| Blood Runner, no guesses / llama.cpp, text guesses | 1.20 (1.16 to 1.27) | 0.56 (0.43 to 0.67) |
| Blood Runner, no guesses / llama.cpp, context in 8 bits | 1.16 (1.11 to 1.24) | 0.60 (0.54 to 0.71) |
| Blood Runner, no guesses / llama.cpp, no guesses | 1.20 (1.15 to 1.25) | 0.58 (0.50 to 0.63) |
| Blood Runner, no guesses / llama.cpp, context in 8 bits, locked, 3 guesses, batches of 256 | 1.23 (0.93 to 1.30) | 0.38 (0.30 to 0.47) |
| Blood Runner, no guesses / llama.cpp, context in 8 bits, locked, no checkpoints | 1.15 (1.10 to 1.23) | 0.75 (0.54 to 1.07) |
| Blood Runner, no guesses / the best of these for each reply | 1.13 (0.93 to 1.23) | 0.79 (0.54 to 1.07) |

| Work | New tokens in a follow-up | Tokens written | Pieces of text |
| --- | ---: | ---: | ---: |
| Blood Runner | 26 (26 to 26) | 3,072 | 3,072 |
| Blood Runner, no guesses | 26 (26 to 26) | 3,072 | 3,072 |
| llama.cpp, no guesses, no checkpoints | 26 (26 to 26) | 3,072 | 3,072 |
| llama.cpp, 3 guesses, batches of 256 | 26 (26 to 26) | 3,000 | 3,000 |
| llama.cpp, text guesses | 26 (26 to 26) | 3,051 | 3,051 |
| llama.cpp, context in 8 bits | 26 (26 to 26) | 3,021 | 3,021 |
| llama.cpp, no guesses | 26 (26 to 26) | 3,051 | 3,051 |
| llama.cpp, context in 8 bits, locked, 3 guesses, batches of 256 | 26 (26 to 26) | 3,039 | 3,039 |
| llama.cpp, context in 8 bits, locked, no checkpoints | 26 (26 to 26) | 3,072 | 3,072 |

</details>

### Qwen3 0.6B

- Blood Runner: `./blood-runner`
- llama.cpp: `llama-b13792/llama-server`
- llama.cpp, guesses: `llama-b13792/llama-server --spec-type ngram-cache`
- llama.cpp, top-k 1: `llama-b13792/llama-server --samplers top_k --top-k 1`
- llama.cpp, no copies of prompts: `llama-b13792/llama-server --cache-ram 0`
- llama.cpp, batches of 2048: `llama-b13792/llama-server -ub 2048`
- llama.cpp, no checkpoints: `llama-b13792/llama-server --ctx-checkpoints 0`
- llama.cpp, context in 8 bits: `llama-b13792/llama-server --cache-type-k q8_0 --cache-type-v q8_0`

#### questions: up to 256 tokens per reply

| Setup | First text, 26 to 211 tokens | First text, follow-up | Tokens per second | In single rounds |
| --- | ---: | ---: | ---: | ---: |
| Blood Runner | 0.01 s | 0.02 s | 471.2 | 460.9 to 471.2 |
| llama.cpp | 0.02 s | 0.03 s | 355.4 | 350.6 to 355.5 |
| llama.cpp, guesses | 0.02 s | 0.03 s | 311.8 | 307.9 to 312.1 |
| llama.cpp, top-k 1 | 0.02 s | 0.03 s | 357.3 | 356.4 to 357.1 |
| llama.cpp, no copies of prompts | 0.01 s | 0.03 s | 355.8 | 355.3 to 355.9 |
| llama.cpp, batches of 2048 | 0.02 s | 0.03 s | 354.5 | 354.0 to 354.9 |
| llama.cpp, no checkpoints | 0.02 s | 0.03 s | 355.9 | 353.9 to 355.9 |
| llama.cpp, context in 8 bits | 0.02 s | 0.03 s | 305.6 | 305.6 to 305.8 |

| Reply by reply | Writing speed | Wait for the first text |
| --- | ---: | ---: |
| Blood Runner / llama.cpp | 1.32 (1.29 to 1.36) | 0.75 (0.62 to 0.95) |
| Blood Runner / llama.cpp, guesses | 1.47 (0.54 to 1.82) | 0.76 (0.64 to 0.97) |
| Blood Runner / llama.cpp, top-k 1 | 1.32 (1.29 to 1.35) | 0.76 (0.61 to 0.95) |
| Blood Runner / llama.cpp, no copies of prompts | 1.32 (1.29 to 1.36) | 0.86 (0.74 to 0.96) |
| Blood Runner / llama.cpp, batches of 2048 | 1.33 (1.29 to 1.36) | 0.75 (0.62 to 0.96) |
| Blood Runner / llama.cpp, no checkpoints | 1.32 (1.29 to 1.36) | 0.75 (0.63 to 0.95) |
| Blood Runner / llama.cpp, context in 8 bits | 1.54 (1.45 to 1.61) | 0.75 (0.67 to 0.93) |
| Blood Runner / the best of these for each reply | 1.31 (0.54 to 1.35) | 0.86 (0.74 to 0.97) |

| Work | New tokens in a follow-up | Tokens written | Pieces of text |
| --- | ---: | ---: | ---: |
| Blood Runner | 246 (45 to 313) | 15,894 | 15,864 |
| llama.cpp | 252 (45 to 313) | 16,596 | 16,569 |
| llama.cpp, guesses | 252 (45 to 313) | 16,578 | 16,551 |
| llama.cpp, top-k 1 | 252 (45 to 313) | 16,596 | 16,569 |
| llama.cpp, no copies of prompts | 252 (45 to 313) | 16,596 | 16,569 |
| llama.cpp, batches of 2048 | 252 (45 to 313) | 16,596 | 16,569 |
| llama.cpp, no checkpoints | 252 (45 to 313) | 16,596 | 16,569 |
| llama.cpp, context in 8 bits | 246 (42 to 313) | 16,905 | 16,875 |

#### documents: up to 128 tokens per reply

| Setup | First text, 976 tokens | First text, 3,105 tokens | First text, 8,877 tokens | First text, 24,061 tokens | First text, follow-up | Tokens per second | In single rounds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood Runner | 0.07 s | 0.27 s | 1.16 s | 5.80 s | 0.02 s | 227.8 | 222.1 to 228.5 |
| llama.cpp | 0.09 s | 0.37 s | 1.77 s | 9.99 s | 0.05 s | 198.0 | 194.7 to 198.6 |
| llama.cpp, guesses | 0.08 s | 0.37 s | 1.75 s | 9.89 s | 0.05 s | 154.8 | 152.5 to 155.0 |
| llama.cpp, top-k 1 | 0.09 s | 0.37 s | 1.74 s | 9.77 s | 0.05 s | 199.0 | 198.9 to 199.1 |
| llama.cpp, no copies of prompts | 0.09 s | 0.36 s | 1.72 s | 9.71 s | 0.05 s | 198.6 | 198.5 to 198.6 |
| llama.cpp, batches of 2048 | 0.09 s | 0.37 s | 1.73 s | 9.76 s | 0.05 s | 198.3 | 198.3 to 198.5 |
| llama.cpp, no checkpoints | 0.09 s | 0.37 s | 1.74 s | 9.82 s | 0.05 s | 198.7 | 198.3 to 198.7 |
| llama.cpp, context in 8 bits | 0.09 s | 0.39 s | 1.83 s | 10.31 s | 0.05 s | 219.1 | 218.4 to 220.2 |

| Reply by reply | Writing speed | Wait for the first text |
| --- | ---: | ---: |
| Blood Runner / llama.cpp | 1.14 (1.07 to 1.27) | 0.63 (0.43 to 0.81) |
| Blood Runner / llama.cpp, guesses | 1.49 (1.30 to 1.58) | 0.63 (0.43 to 0.83) |
| Blood Runner / llama.cpp, top-k 1 | 1.14 (1.07 to 1.27) | 0.64 (0.43 to 0.81) |
| Blood Runner / llama.cpp, no copies of prompts | 1.14 (1.07 to 1.27) | 0.64 (0.43 to 0.81) |
| Blood Runner / llama.cpp, batches of 2048 | 1.14 (1.07 to 1.27) | 0.64 (0.43 to 0.80) |
| Blood Runner / llama.cpp, no checkpoints | 1.14 (1.07 to 1.27) | 0.64 (0.42 to 0.81) |
| Blood Runner / llama.cpp, context in 8 bits | 1.02 (0.78 to 1.32) | 0.60 (0.46 to 0.79) |
| Blood Runner / the best of these for each reply | 1.02 (0.78 to 1.27) | 0.64 (0.46 to 0.83) |

| Work | New tokens in a follow-up | Tokens written | Pieces of text |
| --- | ---: | ---: | ---: |
| Blood Runner | 76 (57 to 155) | 1,461 | 1,461 |
| llama.cpp | 78 (57 to 155) | 1,455 | 1,455 |
| llama.cpp, guesses | 78 (57 to 155) | 1,455 | 1,455 |
| llama.cpp, top-k 1 | 78 (57 to 155) | 1,455 | 1,455 |
| llama.cpp, no copies of prompts | 78 (57 to 155) | 1,455 | 1,455 |
| llama.cpp, batches of 2048 | 78 (57 to 155) | 1,455 | 1,455 |
| llama.cpp, no checkpoints | 78 (57 to 155) | 1,455 | 1,455 |
| llama.cpp, context in 8 bits | 84 (57 to 144) | 1,536 | 1,536 |
