# Use Codex with Qwen4

[Codex](https://github.com/openai/codex) is OpenAI's coding agent. It can use Qwen4 on your Mac for its work.

1. Start the server. The instructions and tools of Codex take about 8,000 tokens, and everything that it reads and writes is added to them. Codex therefore needs a longer context than most apps:

   ```sh
   ./blood-runner --model qwen4 --metal --ctx 65536 --serve 8181
   ```

2. Write this into the file `~/.codex/blood.config.toml`:

   ```toml
   model = "blood-runner"
   model_provider = "blood"
   model_context_window = 65536
   model_reasoning_effort = "none"

   [model_providers.blood]
   name = "Blood Runner"
   base_url = "http://127.0.0.1:8181/v1"
   wire_api = "responses"
   ```

3. Start Codex with this profile:

   ```sh
   codex --profile blood
   ```

`codex` without the profile works as before.

## Settings

- `model_context_window` is the number after `--ctx`. When a conversation fills nine tenths of the context, Codex asks the model for a summary and continues with that. The model reads the conversation again to write it.
- `model_reasoning_effort` can be `low`, `high` or `xhigh` for harder work. The model then [thinks](thinking.md) before it answers. Without this line, Codex uses the value in your normal settings.

## What to expect

This was tested with Codex 0.180.0 on a Mac mini with M5 Pro and 24 GB. The first text of a new session came after about 6.5 seconds, and from the third session on after less than one second. In small folders made for the test, Qwen4 repaired a program with failing tests in 20 seconds and renamed a function across several files in 16 seconds.

Codex says that it has no metadata for the model `blood-runner`. You can ignore this message. Codex cannot search the web with this model, because that search runs at OpenAI.
