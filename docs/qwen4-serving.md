# Qwen4-35B-A3B serving

See the [Apple Silicon benchmark results](text-inference-benchmarks.md) for
Qwen4 prefill and generation throughput.

## Quick start

Build from source on Apple Silicon with Crystal and Apple's command line
tools. Download both files from the same [Unsloth UD-IQ4_XS checkpoint revision](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ4_XS).
Shard 1 contains the backbone. Shard 2 holds the per-layer embedding table.

```sh
make build/qwen4_serve
MODEL_DIR=/path/to/UD-IQ4_XS
./build/qwen4_serve \
  --model "$MODEL_DIR/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" \
  --ple "$MODEL_DIR/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
```

The default address is `127.0.0.1:8081`, the model ID is `qwen4-35b-a3b`,
and the context is 8,192 tokens including the answer. Use `--host`,
`--port`, `--model-id`, and `--context` to override these values.
The server uses FP16 keys and values when configured for more than 2,056 tokens.
Resident serving uses a 512-token prefill batch. Windowed serving uses
128-token batches. The standalone benchmark also exercises W2048.
Resident Metal weights are the default. Use `--windowed-weights` to lower
the resident weight footprint, or add `--mtp` to resident mode to enable
native speculative greedy decoding. The first inference can take longer while
Metal warms up and pages in the weights.

In another terminal, check discovery and send a chat request.

```sh
curl --fail-with-body http://127.0.0.1:8081/v1/models
curl --fail-with-body http://127.0.0.1:8081/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Reply with just the word READY."}],"max_tokens":32}'
```

For authentication, set `COGNI_QWEN4_API_KEY` in the server environment
before launch and send the same value in the `Authorization: Bearer` header.
Loopback is the default. If you bind a non-loopback address, use an API key
and terminate TLS before exposing the port.

## OpenAI Python client

Install the SDK in the client environment with `python3 -m pip install openai`.
Choose the endpoint and model ID for the server you started.

| Server | Base URL | Model ID | API key environment variable |
| --- | --- | --- | --- |
| Qwen4 | `http://127.0.0.1:8081/v1` | `qwen4-35b-a3b` | `COGNI_QWEN4_API_KEY` |
| Inkling 2 Mini | `http://127.0.0.1:8080/v1` | `inkling-2-mini` | `COGNI_INKLING2_API_KEY` |

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8081/v1",
    api_key=os.environ.get("COGNI_QWEN4_API_KEY", "local"),
)

with client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "Reply with just the word READY."}],
    max_tokens=32,
    stream=True,
    stream_options={"include_usage": True},
) as stream:
    for event in stream:
        if event.choices:
            print(event.choices[0].delta.content or "", end="", flush=True)
        elif event.usage:
            print(f"\nGenerated tokens: {event.usage.completion_tokens}")
```

Omit `stream` and `stream_options` and read
`response.choices[0].message.content` for a JSON response.
See the [Inkling 2 Mini serving guide](inkling2-serving.md) for that model's
reasoning controls, sampling, native tool calls, and prefix snapshots.

## HTTP surface

| Method and path | Behavior |
| --- | --- |
| `GET /v1/models` | List the loaded model. |
| `GET /v1/models/{id}` | Retrieve that model by ID. |
| `POST /v1/chat/completions` | Generate one assistant choice from text messages. |
| `POST /v1/completions` | Continue a string prompt or a single array of token IDs. |

Qwen4 serves text with `temperature=0`, `top_p=1` and
`reasoning_effort="off"` by default. The current endpoint supports these
values only. Chat supports system, developer, user, and assistant roles.
Tool calls, media inputs, and the Responses API are outside this interface.
The output limit defaults to 256 tokens or the available context, whichever
is smaller. Give an explicit limit with `max_completion_tokens` or
`max_tokens`. Up to four stop strings are supported. JSON responses include
usage. Streaming sends text deltas, a finish reason, optional usage, and
`data: [DONE]`.

Requests are stateless. Send the full message history on each chat turn.
The server keeps the model weights mapped, creates fresh model state per
request, and serves one generation at a time.
