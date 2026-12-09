# Inkling 2 Mini serving

## Quick start

Build the server with the path to a local Inkling 2 Mini IQ4_NL GGUF.

```sh
MODEL=/path/to/Inkling-2-Mini-IQ4_NL.gguf
make build/inkling2_serve
# Optional: set before launch to require a bearer token.
# export COGNI_INKLING2_API_KEY=local-dev-key
./build/inkling2_serve --model "$MODEL"
```

The server listens on `127.0.0.1:8080` and advertises the model ID
`inkling-2-mini`. The default context is 32,768 tokens, subject to
the context supported by the GGUF. The server selects Metal on Apple Silicon
unless it was built with `-Dcpu_only` or started with
`--cpu`. Use `--host`, `--port`,
`--context`, and `--model-id` to change the listener,
context, or ID.

Check model discovery from a second terminal.

```sh
curl -sS http://127.0.0.1:8080/v1/models
```

Use curl to stream a chat request.

```sh
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inkling-2-mini",
    "messages": [{"role": "user", "content": "Reply with just the word READY."}],
    "temperature": 0.6,
    "top_p": 0.95,
    "seed": 17,
    "reasoning_effort": "low",
    "max_completion_tokens": 384,
    "stream": true,
    "stream_options": {"include_usage": true}
  }'
```

The key is read when the server starts. If
`COGNI_INKLING2_API_KEY` is unset, the server does not require
authentication and accepts any client key. To enable authentication, uncomment
the export in the launch example before starting the server, then add
`-H "Authorization: Bearer $COGNI_INKLING2_API_KEY"` to curl
requests.

## OpenAI Python client

The server implements an OpenAI-compatible subset of Chat Completions and
Completions. Run `python3 -m pip install openai` in the client environment
before trying this streaming example.

```python
import os

from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8080/v1",
    api_key=os.environ.get("COGNI_INKLING2_API_KEY", "local"),
)

with client.chat.completions.create(
    model="inkling-2-mini",
    messages=[{"role": "user", "content": "Reply with just the word READY."}],
    max_tokens=384,
    temperature=0.6,
    top_p=0.95,
    seed=17,
    extra_body={"reasoning_effort": "low"},
    stream=True,
    stream_options={"include_usage": True},
) as stream:
    for chunk in stream:
        if chunk.choices:
            print(chunk.choices[0].delta.content or "", end="", flush=True)
        elif chunk.usage:
            print(f"\nCompletion tokens: {chunk.usage.completion_tokens}")
```

Use `client.chat.completions.create(..., stream=False)` for a
non-streaming response and read
`response.choices[0].message.content`. The example uses sampling;
omitting temperature selects greedy generation.

## HTTP surface

| Method and path | Behavior |
| --- | --- |
| `GET /v1/models` | List the one loaded model. |
| `GET /v1/models/{id}` | Return that model when the ID matches. |
| `POST /v1/chat/completions` | Generate one assistant choice from chat messages. |
| `POST /v1/completions` | Complete a string prompt or one array of token IDs. |

JSON is the default response. With `"stream": true`, the server
returns Server-Sent Events, flushes each delta, sends a final finish-reason
chunk, optionally sends a usage chunk, and terminates with
`data: [DONE]`. For streamed usage, set
`"stream_options": {"include_usage": true}`. The final usage event
has an empty `choices` array. Non-streaming responses always
include usage.

Chat messages accept `system`, `developer`, `user`, and `assistant`, plus
`tool` for [native function results](#native-function-calls). Regular message
content may be a string or a non-empty array of text parts shaped as
`{"type":"text","text":"..."}`. System and developer content use the
model template system-message path. Native tool results use string content.
The server emits one choice and handles one generation at a time. Concurrent
HTTP requests wait for the active generation.

For chat requests, the tokenizer accepts
`reasoning_effort` values `none`,
`minimal`, `low`, `medium`,
`high`, `xhigh`, and `max`. The default is
`high`. Thinking-frame text is hidden from chat content, but its
tokens count toward completion usage and the output limit. The model can emit
thinking tokens even when effort is `none`.

## Sampling, context, and finish reasons

Each completion applies these defaults.

| Setting | Default | Notes |
| --- | --- | --- |
| `temperature` | `0` | Greedy target decode. Positive values sample from the full target logits. |
| `top_p` | `1` | Nucleus sampling limit for positive temperature. |
| `seed` | unset | Seeds the sampler when supplied. |
| Chat output limit | up to 2,048 tokens | Capped by the remaining context. |
| Text output limit | up to 256 tokens | Capped by the remaining context. |

Temperature must be in `[0, 2]`; top-p must be in
`[0, 1]`. Set both for sampled generation, for example
`temperature=0.6` and `top_p=0.95`. The server accepts
either `max_completion_tokens` or `max_tokens`, not both.
An explicit limit must be positive and fit with the prompt in the allocated
context. A request that exceeds the remaining context returns
`context_length_exceeded`. Chat defaults to at most 2,048 output
tokens; text completions default to at most 256.

The supported finish reasons are `stop` for EOS or a stop string,
`length` when the output limit is reached, and
`tool_calls` when a complete native function call is returned.
Up to four non-empty stop strings are accepted, each no longer than 256 UTF-8
bytes. `logprobs=true` is unsupported. Non-zero presence or
frequency penalties and JSON-schema response formats are unsupported;
`response_format` only accepts `{"type":"text"}`.

## Native function calls

Send OpenAI function definitions in `tools` on `/v1/chat/completions`.
The server uses the function catalog and tool-result frames in the pinned
Inkling 2 Mini chat template. When the model emits a call, keep the assistant
message and append one `role: "tool"` result per call, with its original
`tool_call_id`. The server resolves the function name from that ID when
rendering each result.

```python
import json
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
tools = [{
    "type": "function",
    "function": {
        "name": "read_note",
        "description": "Return the text of a named release note.",
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
            "additionalProperties": False,
        },
    },
}]
history = [{"role": "user", "content": "Read the 'current' release note and report its code."}]
options = dict(model="inkling-2-mini", tools=tools, tool_choice="auto",
               reasoning_effort="low", temperature=0.6, top_p=0.95, seed=17,
               max_completion_tokens=384)

reply = client.chat.completions.create(messages=history, **options).choices[0]
if reply.finish_reason == "tool_calls":
    history.append(reply.message.model_dump(
        include={"role", "content", "tool_calls"}, exclude_none=True
    ))
    for call in reply.message.tool_calls:
        args = json.loads(call.function.arguments)
        if call.function.name != "read_note" or args != {"name": "current"}:
            raise ValueError("Unexpected tool or arguments")
        history.append({
            "role": "tool", "tool_call_id": call.id, "content": "Release code: TERN-4826",
        })
    reply = client.chat.completions.create(messages=history, **options).choices[0]
print(reply.message.content)
```

`tool_choice` accepts `auto` and `none`. The default is `auto` when you
send `tools`. With `none`, prior tool results remain part of the history
and the server suppresses new calls. If the request supplies a catalog, the
server keeps it in the prompt and appends the text-only instruction after the
history. Send the same ordered `tools` catalog across `auto` and `none`
requests to keep the shared prompt prefix eligible for KV reuse.
Function names use 1–64 ASCII letters,
digits, underscores, or hyphens. A tool call contains an object serialized
as a string in `function.arguments`. The server checks the call frame and
the advertised function name. The client validates argument schemas and
permissions and executes the tool. Required or named selection,
`parallel_tool_calls`, and grammar-constrained `strict: true` are unsupported.

With streaming, text arrives in `delta.content`. The complete indexed
`delta.tool_calls` array arrives in one event before the `tool_calls` finish
reason. Reuse the ID from that event when submitting the result.
Prompt-described calls remain supported for older requests that omit `tools`
and `tool_choice`.

The function catalog is at the start of the rendered prompt. Stable
definitions, tool order, and initial messages preserve the matching prefix
between requests. When moving a harness to structured tools, build its sealed
prefix snapshot from the new rendered token IDs.

## KV layouts and defaults

The server prefill profile defaults to `fast`. On a supported
three-pass resident Metal configuration, its automatic KV layout is
`fp16-all`. Otherwise, automatic selection uses FP32 KV. QBit P4
is not the server default. The standalone generator has a different default:
FP32 KV. `--kv-cache` overrides
`INKLING2_KV_CACHE`; accepted values are
`fp32`, `fp16-global`, `fp16-all`, and
`qbit-p4`. The documented FP16 layouts require the supported
three-pass fast Metal profile. FP32 is the reference and broadest fallback.
Unsupported explicit layouts fail during startup; the server does not silently
replace QBit P4 with FP16. See
[FP16 and QBit P4 storage](inkling2-inference.md#fp16-kv-storage).

For QBit P4, pass `--kv-cache qbit-p4` or set
`INKLING2_KV_CACHE=qbit-p4`. The layout packs global KV rows older
than the most recent 1,024 prompt rows into four-bit storage. Sliding visits,
the recent 1,024 global prompt rows, and generated rows stay in FP16. Packing
is used when the prompt is longer than 1,024 tokens and the completion budget
is at least two tokens. QBit P4 uses scalar decode; it disables automatic
n-gram verification and cannot be combined with explicit n-gram verification,
DSpark, or `--prefix-cache-step`. K/V rounding changes numerical
results. To return to an uncompressed layout, use
`--kv-cache fp16-all` on the supported fast profile or
`--kv-cache fp32`.

## Offline QBit P4 prefix snapshots

An offline snapshot stores the model state at an exact prompt token prefix.
Export requires Apple Silicon Metal, QBit P4, the fixed three-pass fast
profile, more than 1,024 prompt tokens, room for two more rows, and a new
destination directory. It is tied to the exact GGUF bytes, context, and
prefill tile. Save and serve with the same model, context, and tile settings.
For example, use the default 32,768-token server context and let both tools
select their default fast tile:

```sh
MODEL=/path/to/Inkling-2-Mini-IQ4_NL.gguf
python3 - <<'PY' > prefix-prompt.txt
import random

rng = random.Random(7)
print(" ".join(f"{rng.getrandbits(32):08x}" for _ in range(2048)), end="")
PY
PREFIX=/path/to/new-prefix-archive

make build/inkling2_generate
make build/inkling2_serve
./build/inkling2_generate --model "$MODEL" --context 32768 \
  --kv-cache qbit-p4 --prompt "$(cat prefix-prompt.txt)" --tokens 0 \
  --save-prefix-snapshot "$PREFIX"
./build/inkling2_serve --model "$MODEL" --context 32768 \
  --kv-cache qbit-p4 --prefix-snapshot "$PREFIX"
```

The deterministic prompt exceeds the 1,024-token export minimum. The
generator encodes it as one user message with the default chat template.
From a second terminal in the checkout, send the saved message and inspect
the final usage event for the cache hit.

```sh
python3 - <<'PY' | curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" --data-binary @-
import json
from pathlib import Path

print(json.dumps({
    "model": "inkling-2-mini",
    "messages": [{"role": "user", "content": Path("prefix-prompt.txt").read_text()}],
    "max_completion_tokens": 8,
    "stream": True,
    "stream_options": {"include_usage": True},
}))
PY
```

For a multi-message conversation or custom reasoning effort, export the exact
token IDs, including the template tokens, with
`--token-ids-file`. Use the native tokenizer to compute those IDs before
export. The snapshot writer refuses
an existing destination. The manifest fingerprints the full GGUF, context,
and prefill tile, and checksums every component; server startup reads the GGUF
to verify its fingerprint.

When `--prefix-snapshot` is set, the default is to retain the
verified restored baseline state on the GPU, look back 64 tokens from the
prompt end for a suffix checkpoint, and batch retained suffix prefill. Set
`--prefix-snapshot-lookback 0` to disable that checkpoint while
keeping retention. Set `--no-prefix-snapshot-batch-suffix` for
scalar suffix replay. Batched suffix prefill uses tiles of 5–64 rows and
falls back to scalar for shorter tails; decode remains scalar. Batched and
scalar prefill can produce different logits. Lookback and batching require
retention and are not available with `--no-retain-prefix-snapshot`.

With retention and lookback, the server initially reserves up to 512
continuation rows within the configured context. It grows the continuation
capacity as a matching request needs more prompt-plus-output space, up to the
context limit. The retained baseline and mutable working state use GPU memory;
growth can increase that footprint. Replacing files on disk does not replace
the loaded archive. Restart the server to load a changed archive.

Check `usage.prompt_tokens_details.cached_tokens` in the JSON
response. For streams, enable usage as shown above. A nonzero value means
the request restored the archive or a retained continuation at that prompt
position. It is normally the archived prefix length on the first hit and can
be the longer retained continuation position later. An offline snapshot miss
uses ordinary QBit P4 prefill and omits this field.

## Progressive P4 decode

Pass `--progressive-p4` to `inkling2_serve` or `inkling2_generate` to
opt in to reading a subset of cold pages during decode. The flag selects
QBit P4 if no KV layout is specified. It requires the Apple Silicon Metal
fast profile. Set `CONTEXT` and `PREFILL_TILE` to the `context` and
`prefill_tile` values in the snapshot manifest. The context limit must
leave room for the suffix and generation.

```sh
./build/inkling2_serve --model "$MODEL" --context "$CONTEXT" \
  --prefill-tile "$PREFILL_TILE" --prefix-snapshot "$PREFIX" --progressive-p4
```

In Crystal, construct `ML::GGUF::Inkling2Engine` with `metal: true`,
`fast_prefill: true`, `kv_cache: ML::GGUF::Inkling2KVCache::QbitP4`, and
`progressive_p4: true`. `load_prefix_snapshot` accepts the same v1 archive
in both modes. Progressive P4 transposes eligible cold K in place. V and
the FP16 tail keep their existing layouts. Below 496 complete cold pages,
the cache keeps the ordinary QBit P4 layout and reader. At or above that
threshold, each global visit scans the sign plane, reranks 128 candidates with
the second bit, and reads the exact P4 rows of the best 64 pages along with
the FP16 tail and any partial cold page. The prompt and its batched suffix
use dense attention. Decode also uses dense attention outside the
selector's limits.
Sparse decode can change generated tokens. Omit `--progressive-p4` to use
dense attention with the same QBit P4 snapshot.

## Greedy decode and DSpark

On supported three-pass Metal with FP32 or FP16 KV, the server automatically
enables exact n-gram verification for greedy generation. Set
`--no-ngram` to force scalar greedy decode. QBit P4 uses scalar
decode and disables this path.

To load the native DSpark drafter, pass its checkpoint and keep the checkpoint
`config.json` beside the weight file:

```sh
./build/inkling2_serve --model /path/to/Inkling-2-Mini-IQ4_NL.gguf \
  --dspark /path/to/mtp.safetensors
```

DSpark requires fixed three-pass resident Metal and is incompatible with
QBit P4, n-gram verification, LoopCD, loop tracing, and adaptive or depth
speculation. The server uses it only for greedy requests whose output limit
is at least eight tokens. Positive-temperature requests use target sampling.
Greedy DSpark starts with two scalar steps, then verifies
one candidate at a time against the target. After six consecutive accepted
pairs, it can try three candidates if drafting has paid for itself. A wide
round that fails to pay for itself returns to pairs. The scalar cost budget
limits work on low-acceptance continuations. Only target-confirmed tokens are
returned. The draft context is limited to the most recent 1,023 positions.

On Metal, the server binds aligned DSpark BF16 tensors directly from their
read-only checkpoint mapping. Checkpoints that cannot use this mapping are
uploaded on demand. In a warm-page-cache Python test with a newly constructed
engine, the first target-verifier round took 42–43 ms with the mapping and
124–130 ms with lazy copies. The mapped runs completed 49 speculative rounds
versus one with lazy copies, with identical 97-token continuations. Peak
process memory footprint fell from about 870 MiB to 264 MiB in this test.
These figures exclude Metal-visible model memory from the process footprint.

For workloads with a predictable vocabulary, set
`INKLING2_DSPARK_VOCAB_RANKING=/path/to/token-ids.txt` before starting the server.
Use one unpadded token ID from the model's tokenizer per line, in descending
priority. The draft head scores up to 8,192 distinct IDs, including the prompt
IDs and EOS before filling the remaining slots from the ranking. Prompts whose
required IDs exceed that budget use the full draft head. The option requires a
Q8_0 output head. The target still verifies every proposed token against the
full vocabulary. Draft acceptance and generation speed depend on the ranking
and prompt. The full draft head remains the default.

During greedy DSpark decoding, the history path can propose a four-row
block before running the neural draft. Two earlier occurrences of a six- to
eight-token suffix must agree on all three next tokens. The lookup uses up to
4,096 prompt tokens and the generated continuation. The same full target
verifier commits the accepted prefix. A history block that commits fewer than
three rows disables history proposals for the rest of the completion. The
neural controller keeps its own width and debt policy. History works with
either draft vocabulary mode. Set `INKLING2_DSPARK_HISTORY=0` to disable it
for diagnostics.

On a warm M2 Max in Release mode with the full draft head, the default
history path raised median decode throughput from 44.75 to 52.72 tok/s on a
repetitive sensor log, improving all four pairs. Python, prose, and a
2,048-token Crystal prompt had median changes within 1.6%. Each run matched
all 129 greedy token IDs, including the Crystal case that committed two
rows and retired history proposals. A separate test with the ranked draft
head raised sensor-log throughput from 46.01 to 53.22 tok/s. Metal API and
GPU validation covered repeated requests with prefix reuse and draft
window rollover.

Four-row verification with an even channel count shares the attention
output projection's input loads across two channels per SIMD group. The
convolution keeps its existing per-channel accumulation and history layout.
On a warmed M2 Max, forcing four-row DSpark verification on a Python
completion raised median decode throughput from 51.81 to 52.72 tok/s in four
paired comparisons, with identical 129-token continuations. An adaptive
Crystal completion exercised the four-row path only three times and showed
no measurable throughput change.

## Measured M2 Max observations

These are measurements from specific local runs, not a throughput guarantee.
Prefill (PP) and generation (TG) depend on prompt, continuation, model, and
host state. For broader engine notes, see
[Inkling 2 text inference](inkling2-inference.md#metal-throughput-on-apple-m2-max).

A warm server using the Mini IQ4_NL GGUF and FP32 KV completed fixed token-ID
prompts as follows:

| Prompt tokens | Time to first token | Decode after first token | Requests |
| ---: | ---: | ---: | ---: |
| 1,024 | 1.75 s | 29.6 tok/s | 1 |
| 8,192 | 13.25 s | 25.8 tok/s | 3, median |

Time to first token includes the HTTP request and prompt evaluation.

On the same host, OpenAI SDK greedy streams with and without n-gram drafting
returned identical output and finish reasons in these fixtures:

| Continuation | Prompt tokens | Generated tokens | Scalar greedy | Default n-gram |
| --- | ---: | ---: | ---: | ---: |
| Prose | 81 | 49 | 33.91 tok/s | 33.79 tok/s |
| Repeated text | 104 | 97 | 33.86 tok/s | 53.65 tok/s |
| Repeated text across the 1,024-token window | 1,022 | 97 | 29.99 tok/s | 50.68 tok/s |

A separate quiet-host DSpark check used 49 greedy output tokens per run:

| Prompt | Tokens | Scalar (tok/s) | DSpark (tok/s) |
| --- | ---: | ---: | ---: |
| Python | 104 | 34.82 | 44.00 |
| Python | 1,022 | 30.38 | 32.22 |
| Prose | 81 | 34.66 | 32.48 |

The DSpark short-prompt values are medians of two quiet pairs each; the long
Python value is one quiet pair. These small, prompt-specific samples do not
establish a general speedup.

## Serving classes

The server composes these types.

| Type | Responsibility |
| --- | --- |
| [OpenAI::Handler](../src/ml/serve/openai.cr#L54) | HTTP routes, bearer authentication, request validation, and JSON/SSE serialization. |
| [Inkling2Backend](../src/ml/serve/inkling2.cr#L9) | Tokenizes accepted requests, applies context limits, and prepares a generation. |
| [Inkling2ChatOutput](../src/ml/serve/inkling2_chat_output.cr#L5) | Hides non-text control frames and extracts complete native function calls. |
| [Inkling2Sampling](../src/ml/serve/inkling2_sampling.cr#L3) | Temperature and top-p sampler used for positive-temperature generation. |
| [OpenAI::Options and Result](../src/ml/serve/openai.cr#L14) | Generation settings and response accounting passed between the handler and backend. |

To embed the HTTP handler in a Crystal application, construct an engine and
pass it to the backend. This minimal server uses CPU inference and a
2,048-token context. Save it as `local_server.cr`.

```crystal
require "ml/serve/inkling2"

engine = ML::GGUF::Inkling2Engine.new(ARGV[0], 2048, metal: false, resident: false)
begin
  backend = ML::Serve::Inkling2Backend.new(engine)
  api_key = ENV["COGNI_INKLING2_API_KEY"]?.presence
  handler = ML::Serve::OpenAI::Handler.new(backend, "inkling-2-mini", api_key)
  server = HTTP::Server.new(handler)
  server.bind_tcp("127.0.0.1", 8080)
  server.listen
ensure
  engine.close
end
```

Run from the checkout with the model path after `--`.

```sh
CRYSTAL_PATH="$PWD/src:$(crystal env CRYSTAL_PATH)" \
  crystal run -Dcpu_only local_server.cr -- ./Inkling-2-Mini-IQ4_NL.gguf
```

See the [server CLI source](../bin/inkling2_serve.cr) for Metal and snapshot
initialization and [Inkling 2 text inference](inkling2-inference.md) for using
the tokenizer, engine, and decode module without HTTP.
