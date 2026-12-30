# Pictures

Qwen4 and Qwen3.5 can look at PNG, JPEG, WebP, GIF and BMP files. This needs `--metal` and macOS 26 or later.

```sh
./blood-runner --model qwen4 --metal --ctx 8192 --image receipt.jpg "What did I buy, and when?"
```

You can use `--image` several times. The pictures come before the first message, or with `--batch` before each one. In `--chat`, type `/image ` and drop a file on the Terminal window.

## In a request

An [app](server.md) sends pictures in the way of OpenAI's clients, in messages from the user or in the results of [tools](tools.md):

```sh
{
  printf '{"messages":[{"role":"user","content":[{"type":"text","text":"What is this?"},'
  printf '{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,'
  base64 -i photo.jpg | tr -d '\n'
  printf '"}}]}]}'
} | curl http://127.0.0.1:8181/v1/chat/completions -H 'Content-Type: application/json' --data-binary @-
```

The file has to be in the request. The server does not load pictures from web addresses, and it does not open files for a client.

## Size

A picture takes one token for every 32 × 32 pixels. Very small pictures are enlarged first, to about 64 tokens. Large ones are made smaller. Unless you set another limit, each takes no more than a quarter of the context:

| `--ctx` | A picture can take up to | That is enough for about |
| ---: | ---: | --- |
| 2048 | 512 tokens | 960 × 540 pixels |
| 8192 | 2,048 tokens | 1,900 × 1,100 pixels |
| 16384 or more | 4,096 tokens | 2,700 × 1,550 pixels |

`--image-tokens` sets another limit, from 64 to 4,096 tokens. A higher one helps with small print. In a request, `"detail": "low"` limits a picture to 256 tokens. `auto`, `high` and `original` use the whole limit.

Every request has to contain the pictures of the whole conversation. As long as the server remembers the conversation, the model does not look at them again. It then answers a later question about a picture as fast as one about a text.

## What is changed or refused

- JPEG photos are turned the way the camera was held.
- Transparent parts become white.
- Of an animated GIF or WebP, the model only sees the first image.
- Files with more than 50 million pixels are refused.
- Pictures that are more than 200 times as long in one direction as in the other are refused.
