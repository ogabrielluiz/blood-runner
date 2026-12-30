# Connect an app

Blood Runner has a server that follows OpenAI's API. An app that lets you enter the address of such a server can use the models on your Mac.

## Start the server

```sh
./blood-runner --model qwen4 --metal --ctx 32768 --serve 8181
```

The other [models](models.md) work the same way. Write their name in place of `qwen4`.

The server is ready when it prints `Blood Runner listening on http://127.0.0.1:8181/v1`. Until then, apps cannot connect. Qwen4 takes 3 to 7 seconds for that on a Mac mini with M5 Pro.

Keep the Terminal window open. Ctrl-C ends the server. If the port is in use, take another number, or `--serve 0`, which picks a free port and prints it.

[Options](command-line.md#all-options) such as `--temperature`, `--think` or `--system` apply to every request that does not set its own value.

## Set up the app

| Setting | What to enter |
| --- | --- |
| Address, also called base URL | `http://127.0.0.1:8181/v1` |
| The same from a Docker container | `http://host.docker.internal:8181/v1` |
| Model | `blood-runner` |
| Key | any text, if the app insists on one |

A server has one model, the one after `--model`, and a request cannot choose another. Names such as `qwen4` only work after `--model`. If an app only accepts certain names, `--alias NAMES` gives the model those names instead, separated by commas.

To test the server, open another Terminal window:

```sh
curl -N http://127.0.0.1:8181/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "What is 2 + 2?"}], "stream": true}'
```

The same server works with OpenAI's libraries, for example in Python:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8181/v1", api_key="any text")
reply = client.chat.completions.create(
    model="blood-runner",
    messages=[{"role": "user", "content": "What is the capital of Brazil?"}],
)
print(reply.choices[0].message.content)
```

The [API reference](api.md) lists all endpoints, settings and errors.

## Choose the size of the context

The context holds the whole conversation, with its instructions, tools and pictures, and the next reply. Many apps send long instructions and dozens of tools with every message. The first message from Open WebUI or Hermes Agent had about 11,000 tokens, and those from seven other apps had between 1,700 and 8,200.

| Use | `--ctx` |
| --- | ---: |
| Most apps | 32768 |
| [Codex](codex.md) | 65536 |
| Hermes Agent, which only starts with at least 64,000 tokens | 65536 |

A longer context leaves less memory for Qwen4's experts, so replies get a little slower. On a Mac mini with M5 Pro and 24 GB, Qwen4 answered questions at 93 tokens per second with a context of 32,768 tokens, and at 91 with one of 65,536.

With a small model, a longer context takes more memory. Qwen3 takes 1.6 GB in all with a context of 8,192 tokens, and 4.4 GB with one of 32,768. Of the small models, only Qwen3.5 can have a context of 65,536.

If a conversation does not fit any more, the server refuses it, and the message says how many tokens it has. Many apps know this error and then shorten the conversation. The server does not do that by itself.

## Several conversations

The server writes one reply at a time, and up to 200 other requests wait for their turn. A waiting request gets no data until then, not even with `"stream": true`, so give your app a long timeout.

Conversations can take turns. For example, two apps can use the server, or Open WebUI can ask for suggested questions after each reply of a chat. While the server answers one conversation, it keeps what it has read of the others in [a file](../src/store.blood). On the Mac mini, going back to a conversation of 10,500 tokens took 0.2 seconds until the first text. Reading it again took 7. This needs `--metal`. Without it, the server only remembers the last conversation.

Conversations often start with the same instructions and tools. If those are a whole system message, the model reads them only once. If two conversations start to differ in the middle of a message, the server notices the place, and from the third conversation on, the model only reads what comes after it.

- **Size.** The file takes up to 4 GB. When it is full, the server first removes the conversation that was used longest ago. `--remember 10` allows 10 GB, and `--remember 0` keeps only the last conversation.
- **Wear on the disk.** The server writes no more than 100 GB in 24 hours, and nothing while less than 10 GB of the disk is free.
- **Privacy.** The file is in your folder for temporary files and has no name there, so other programs do not find it. It is gone when the server ends, even after a crash. Its contents may stay on the disk until macOS uses the space again. With `--remember 0`, the server writes no such file.

## Who can use the server

The server listens on `127.0.0.1` only and has no password. Every program on this Mac can use it. That includes:

- Docker containers
- web pages that this Mac serves itself at `http://localhost` or `http://127.0.0.1`
- most desktop apps that are built from web pages, for example with Electron

Sites on the web cannot use it. The same is true for a page that you open as a file, and for a page at another name of this Mac, such as `http://my-mac.local:3000`.

Do not make the server reachable from the network.

## If something goes wrong

| What you see | What to do |
| --- | --- |
| The app cannot connect | Wait until the server prints that it is listening, and compare the address and the port |
| `use model 'blood-runner'` | Enter this name in the app, or start the server with `--alias` and the name that the app sends |
| `This model's maximum context length is …` | Start a new conversation, or start the server with a larger `--ctx` |
| `unsupported request field …` | Turn this setting off in the app. The [API reference](api.md#settings) lists those that work |
| `this server only answers to names of this Mac` | Use `127.0.0.1` in the address |
| `cannot listen on port …` | Take another port, or `--serve 0` |
| `the GPU has too little free memory` | Quit other programs that hold a model, and close apps that you do not need |
| Every reply takes a long time to start | The app may ask the model to [think](thinking.md) each time. Or it changes the beginning of the conversation, and the model reads all of it again. Start the server with `--stats`, and after each reply it shows how many tokens were `cached`, which means that the model did not read them again |
