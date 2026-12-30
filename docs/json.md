# Replies in JSON

With a [JSON schema](https://json-schema.org/understanding-json-schema/), every finished reply is JSON that follows the [rules of the schema](#which-rules-hold), at any temperature. OpenAI calls this structured outputs. While the model writes, Blood Runner only allows tokens that can still lead to a value that fits the schema.

On the command line, `--schema FILE` does this for a single prompt, `--stdin`, `--batch` and `--chat`. The [server](server.md) takes the schema from each request, in the form that OpenAI's clients send:

```sh
curl http://127.0.0.1:8181/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Where is Recife, and how many people live there?"}],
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

`"response_format": {"type": "json_object"}` allows any JSON object.

## Write a schema that helps the model

The model reads the schema at the end of the last question, or at the end of the instructions if there is no question. With `--raw`, it does not see the schema.

- Clear names and a `description` for a field tell the model what belongs there.
- Every required field gets a value, so allow `null` where there may be nothing to say.
- The fields come in the order of the schema. Optional fields can be missing.
- If the schema has `properties`, a reply only has fields that are named there or under `required`, unless `additionalProperties` allows others.
- The model reads the schema again with every new question. For Qwen4 on a Mac mini with M5 Pro, that takes a little less than a second per 1,000 tokens.

## Which rules hold

| Kind of value | Rules that every finished reply follows |
| --- | --- |
| Any value | `type`, `enum`, `const`, `anyOf`, `oneOf` (read as `anyOf`, so a value can fit more than one choice), `allOf`, `$ref` to a place in the schema, such as `#/$defs/name` |
| Objects | `properties`, `required`, `additionalProperties`, `propertyNames` (only as a list of names) |
| Lists | `items`, `prefixItems`, `minItems`, `maxItems` |
| Numbers | `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `multipleOf` |
| Strings | `minLength`, `maxLength`, `pattern`, `format` |

- **Formats.** Blood Runner enforces `date`, `time`, `date-time`, `duration`, `uuid`, `hostname` (except for its length), `email`, `ipv4` and `ipv6`. Other formats are only hints for the model.
- **Patterns.** A pattern means the same as in JavaScript with the `u` flag. Strings with a `pattern` or `format` have no `\u` escapes.
- **Numbers.** With a limit or `multipleOf`, a number has up to 19 digits before the point, up to 16 after it and no exponent.
- **Other keywords.** Blood Runner does not enforce them, but the model reads them as hints. Most only describe a value, such as `title`, `default` and `examples`. `nullable` from OpenAPI does not allow `null` either, so write `"type": ["string", "null"]` instead.

## Which schemas are refused

If a schema has a rule that Blood Runner cannot enforce, the server refuses the request with status 400, and the message names the rule. This also happens if the request has `"strict": false`. These rules are refused:

- `not`, `if`, `then`, `else`, `patternProperties`, `minProperties`, `maxProperties`, `uniqueItems`, `contains`, `minContains`, `maxContains`, `unevaluatedProperties`, `unevaluatedItems`, `dependentRequired`, `dependentSchemas`, `dependencies`, `$dynamicRef` and `$recursiveRef`
- references to other files, to an `$id` or to an `$anchor`
- `propertyNames` with anything but a list of names, such as a `pattern`
- patterns with word boundaries, back references, look-behind or look-ahead. Only `(?!x)` works, where `x` is a single character or class
- patterns with a `^` inside a group. Write `^a$|^b$` instead of `(^a$)|(^b$)`
- patterns that count far in a part of the string, such as `^[A-Z][a-z]{1,300}$`. If the whole pattern is one counted class between `^` and `$`, as in `^.{1,300}$`, any number works
- `multipleOf` with decimals from 100 on, such as 150.5, or with more than 16 decimals
- two steps for one number that do not fit together, such as `"type": "integer"` with `"multipleOf": 1.5`

A schema can have up to 100 different patterns, and each format that Blood Runner enforces counts as one of them. If a schema takes too much work to read, it is refused as too large.

[Tools](tools.md#what-is-certain-about-a-call) are different. There, Blood Runner leaves out a rule that it cannot enforce, unless the function is strict.

## Together with tools

With [tools](tools.md) and a schema in one request, the model can call a function or answer in JSON. It then reads the schema at the end of its instructions. If the schema changes during a conversation, the model reads the whole conversation again.

If the model writes some text before a call or before the JSON, this text comes as `reasoning_content`, because libraries take all other text for the answer. The small models sometimes call a function over and over instead of answering.

## When a reply is incomplete

With the `finish_reason` `stop`, a reply is complete, unless one of the texts in `stop` cut it short. With `length`, the reply reached its limit or the end of the context, and it can be incomplete. On the command line, `--json` writes `context` for the end of the context.

Some schemas can lead a reply to a point where no token fits any more. Then the request fails with status 500 and a message, or with an error event if the reply is streamed. This can happen in three cases:

- A string has a length limit, a `pattern` and a `format`, or two of these. Blood Runner checks each of them on its own.
- A pattern asks for a rare character that takes several tokens.
- The choices of a schema look alike for so long that there are more than 256 ways to read the reply.
