# HTTP server

`cria serve` puts one bundle behind the chat APIs of OpenAI and Anthropic.

```sh
cargo build --release -p cria-cli --features vulkan,cuda
cria serve qwen4.cria --backend cuda
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
answer = client.chat.completions.create(model="any", messages=[{"role": "user", "content": "Hi!"}])
```

```python
from anthropic import Anthropic

client = Anthropic(base_url="http://127.0.0.1:8080", api_key="none")
message = client.messages.create(model="any", max_tokens=1000, messages=[{"role": "user", "content": "Hi!"}])
```

On a Mac, build with `--features metal` and leave out `--backend`. On a computer with several GPUs, `--gpu` takes the number that `cria probe` shows. By default it is the first discrete one.

The server has one model, so it accepts any model name and answers with its own. Requests that do not set a temperature use the settings from the checkpoint's `generation_config.json`.

## Who may ask

Without a key the server only listens on this computer, and only answers requests that are addressed to `localhost` or a loopback address. A web page that points a name of its own at the server is turned away. There are no CORS headers, so pages from other sites cannot read answers either.

To let other computers in, set a key. It is checked as a bearer token or as `x-api-key`.

```sh
CRIA_API_KEY=... cria serve qwen4.cria --host 0.0.0.0
```

The connection itself is not encrypted. Put a proxy with TLS in front if the network is not yours.

## What it covers

| Address | Purpose |
|---|---|
| `POST /v1/chat/completions` | OpenAI's chat API, whole or as a stream |
| `POST /v1/messages` | Anthropic's chat API, whole or as a stream |
| `POST /v1/messages/count_tokens` | Length of a prompt |
| `GET /v1/models`, `/v1/models/{id}` | The model, in a form that both SDKs read |
| `GET /slots` | What every slot is doing, without any text |
| `GET /metrics` | Counters for Prometheus |
| `GET /health` | `503` after a step of the engine failed, until one works again |

- **Tools.** Definitions, calls and results are written in the model's own format, with the same tokens as the published tokenizer. Values follow the types in the schema. A string argument is streamed while it grows. `required`, `any` or a named tool make the answer start with a call. Strict schemas are accepted but not enforced.
- **Reasoning.** `reasoning_effort` and `output_config.effort` select a level. The model knows four: `none` turns reasoning off, `minimal` and `low` give low, `medium` and `high` give high, and `xhigh` and `max` give xhigh. `thinking: {"type": "disabled"}` turns it off as well. `budget_tokens` has no effect. Reasoning comes back as `reasoning_content` or as a `thinking` block, and is part of the conversation if the client sends it back. Other models than Qwen4 get [the closest level that they know](models.md#chat).
- **Usage.** Answers count reasoning tokens and prompt tokens that came from the cache.
- **Refused, with a reason:** images and other media, more than one answer, probabilities, penalties, enforced output formats, tools that run on the provider's servers, and stored conversations. The SDKs of Anthropic's API then send whole conversations by themselves. Fields that the server does not know are named once in the log.

## Load

- `--slots` requests run at once and 64 more wait. After that the server answers `503`, or `529` in Anthropic's API, and the SDKs try again on their own.
- A request stops within one step when its client hangs up, also while its prompt is being read.
- A client that stops reading pauses its own request after 4,096 waiting tokens. It loses its slot after five minutes.
- An error in the engine ends the running requests with an error and nothing else. The next request starts fresh.

`--context` limits one request, and `--kv-tokens` all of them together with the cached prompts. [Batched steps, slots and memory](serving.md) explains the scheduler, the prefix cache and the memory plan.

## Tests

`cargo test -p cria-server` talks to the server over real connections, with a scripted model behind it. The official SDKs run against the same model in CI:

```sh
cargo build -p cria-server --example scripted
pip install -r crates/cria-server/tests/sdk/requirements.txt
python -m pytest crates/cria-server/tests/sdk
```

With a real model:

```sh
CRIA_URL=http://127.0.0.1:8080 python -m pytest crates/cria-server/tests/sdk
python crates/cria-server/tests/sdk/soak.py --url http://127.0.0.1:8080 --minutes 30 --clients 24
```

The soak test asks questions with known answers through both SDKs, calls tools, continues conversations and hangs up in the middle. It fails if a request fails, if a slot stays busy, or if the device memory differs from the start by more than 1%.
