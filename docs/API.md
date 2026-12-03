# Cogni-ML Crystal API

This guide describes the source-backed public entrypoints and practical API
surface. The core tensor library and model families have different import and
build requirements. Model-specific guides remain the source for changing
experimental routes and detailed performance evidence.

## Imports and build selection

`require "ml"` loads the core tensor, autograd, NN, and optimizer files from
`src/ml.cr`. It does not load the model families. Use an explicit import for a
reader or model family:

| Use | Import | Main API |
| --- | --- | --- |
| Tensor, autograd, NN layers, optimizers | `require "ml"` | `ML::Tensor`, `ML::Autograd::Variable`, `ML::NN`, `ML::Optim` |
| GGUF metadata/tensor reader | `require "ml/gguf/reader"` | `ML::GGUF::GGUFFile` |
| Safetensors reader | `require "ml/gguf/safetensors"` | `ML::GGUF::SafetensorsFile` |
| Nomic embeddings | `require "ml/gguf/nomic_bert"` | `ML::GGUF::NomicBertMoE` |
| Inkling2 native engine | `require "ml/gguf/inkling2_engine"` and `require "ml/gguf/inkling2_tokenizer"` | `ML::GGUF::Inkling2Engine`, `Inkling2Tokenizer` |
| Inkling2 HTTP serving | `require "ml/serve/inkling2"` | `ML::Serve::Inkling2Backend`, `ML::Serve::OpenAI::Handler` |
| llama.cpp bindings | `require "ml/llm/llama"` | `ML::LLM::Model`, `Context`, `Generator` |

The `ml/gguf/...` model and reader paths are compatibility imports; their
implementations live under `src/ml/models` and `src/ml/formats`. In a checkout,
compile a core CPU program with:

```sh
CRYSTAL_PATH="$PWD/src:$(crystal env CRYSTAL_PATH)" crystal run -Dcpu_only example.cr
```

`-Dcpu_only` selects CPU as the default tensor device and omits guarded Metal
code. `make build_cpu` and `make spec_cpu` are the repository's core CPU
build/spec targets. On macOS, `make build` compiles the Objective-C++ Metal
bridge and links `Metal`, `Foundation`, and `c++`. That target builds only
`src/ml.cr`; model executables can need additional bridge objects, frameworks,
or build flags. For example, the DRAMA Studio target uses
`-Ddrama3_metal` and additional Metal Performance Shaders linkage. Follow the
target and instructions in each model guide rather than assuming that the core
build enables every model backend.

The shard declares Crystal `>= 1.10.0`. Use `ML::VERSION` to report the
version of the loaded core library.

## Tensor, autograd, NN, and optim

### Tensor

`ML::Tensor` stores F32 data and shape/device metadata. Although `ML::DType`
contains other enum values, the current tensor constructor accepts F32 only.
Useful factories include:

- `Tensor.zeros(*dims, device:)`, `ones`, `full(value:)`, `rand`, and `randn`
- `Tensor.from_array(Array(Float32), Shape)` and the rectangular nested-array
  overload
- `Tensor.eye(n)`, `arange(start, stop, step)`, and `linspace(start, stop, count)`

Common instance operations are `reshape`, `transpose`/`t`, `squeeze`,
`unsqueeze`, `flatten`, `clone`, `to_a`, `to_cpu`, and `to_gpu`. `to_cpu!` and
`to_gpu!` mutate the tensor's backing location. Tensor views can share storage;
do not treat a view as an independent allocation.

### Autograd

Wrap a tensor in `ML::Autograd::Variable` to build a graph. Gradient tracking is
off by default; set `requires_grad: true` for inputs that need gradients.
Arithmetic, matrix multiplication, reductions, and activations create tracked
operations where implemented. `backward` accepts an optional upstream
`Tensor`; without one, the result must contain exactly one element. Inspect
leaf gradients through `.grad`, clear one variable with `zero_grad!`, or call
`detach` to get a non-tracking variable over the same data.

### Layers and optimizers

The main trainable layers are `ML::NN::Linear`, `LayerNorm`, and
`MultiHeadAttention`; they expose `forward` (and `call` convenience methods)
and `parameters`. Constructors are:

- `Linear.new(in_features, out_features, bias: true, device: ...)`
- `LayerNorm.new(dim, eps: 1e-5_f32, device: ...)`
- `MultiHeadAttention.new(embed_dim, num_heads, dropout: 0.0_f32, bias: true, device: ...)`
- `MLP.new(in_features, hidden_features, out_features, device: ...)`
- `ViTEncoder.new(img_size:, patch_size:, in_channels:, embed_dim:, depth:, num_heads:, device: ...)`

Attention takes query, key, and value variables, with an optional tensor mask;
`self_attention(x)` is the self-attention shortcut. The ViT encoder accepts
`[batch, channels, height, width]` and returns a patch sequence with a class
token.

`ML::Optim::Adam` accepts an array of variables and provides `zero_grad`,
`step`, `parameters`, `state_dict`, and `load_state_dict`. `SGD`, `StepLR`, and
`ExponentialLR` are also defined in the optimizer source. This is a compact
Crystal library API, not a drop-in PyTorch compatibility layer. Consult
`src/ml/nn` and `src/ml/optim` for current operation coverage. The core
attention backward path is intended for CPU; the GPU attention route is
inference-only.

A complete core example is in [USAGE.md](USAGE.md#training-loop).

## File readers and embeddings

### GGUF

`ML::GGUF::GGUFFile.new(path, mmap_tensors: true)` parses metadata and tensor
indexes and memory maps tensor data by default. It exposes `.metadata`,
`.tensors`, `.tensor(name)`, typed metadata getters such as `.get_string` and
`.get_int`, and `.read_tensor_f32(info)` / `.read_tensor_raw(info)`.

Close the reader in an `ensure` block. A raw byte slice returned for a mapped
tensor depends on the mapping and must not be used after `close`:

```crystal
require "ml/gguf/reader"

reader = ML::GGUF::GGUFFile.new(ARGV[0])
begin
  puts "GGUF v#{reader.version}: #{reader.tensors.size} tensors"
  if info = reader.tensor("token_embd.weight")
    values = reader.read_tensor_f32(info)
    puts "#{info.name}: #{info.type.name}, #{values.size} decoded values"
  end
ensure
  reader.close
end
```

### Safetensors

`ML::GGUF::SafetensorsFile` is a minimal dense-tensor reader for BF16, F16, and
F32 data. It is not a general Hugging Face checkpoint/model loader. Its
`.tensor(name)`, `.tensor_bytes(info)`, and `.read_tensor_f32(info)` methods
mirror the relevant GGUF operations. Close it explicitly; mapped byte slices
expire with the reader:

```crystal
require "ml/gguf/safetensors"

reader = ML::GGUF::SafetensorsFile.new(ARGV[0])
begin
  if info = reader.tensor("model.weight")
    values = reader.read_tensor_f32(info)
    puts "#{info.dtype}: #{values.size} values"
  end
ensure
  reader.close
end
```

### Nomic embeddings

`ML::GGUF::NomicBertMoE` is an inference encoder loaded from a Nomic GGUF. Its
default `from_gguf(path)` selects the F32 CPU backend; the overload accepts a
backend instance. `embed(text)` returns a `Float32` vector, while
`embed_batch(texts)` returns one vector per input. Depth-limited variants are
available for models that support them.

```crystal
require "ml/gguf/nomic_bert"

model = ML::GGUF::NomicBertMoE.from_gguf(ARGV[0])
embedding = model.embed("A sentence to index")
puts "#{embedding.size} dimensions"
```

The loader reads and closes its GGUF reader while constructing the model. The
current `NomicBertMoE` class has no explicit public `close` method; backend and
platform requirements are documented in the
[native Metal embedding overview](../README.md#native-metal-embeddings).
That Metal example initializes `ML::Metal::Device` and passes
`ML::GGUF::MetalBackend`; the CPU example above uses the default F32 backend.

## Native Inkling2 API

The engine API is useful when an application needs direct in-process access.
Construct an `Inkling2Engine` with a GGUF path, sequence capacity, and explicit
backend choice. `prefill(tokens)` returns the last-position logits;
`forward(token)` advances one token and returns logits, and
`forward_greedy(token)` advances and returns the selected token. `reset` begins
a new sequence. Call `close` when done; it releases engine-owned native and
weight resources.

```crystal
require "ml/gguf/inkling2_engine"
require "ml/gguf/inkling2_tokenizer"

engine = ML::GGUF::Inkling2Engine.new(
  ARGV[0], 512, metal: false, resident: false
)
begin
  tokenizer = ML::GGUF::Inkling2Tokenizer.from_gguf(engine.weights.gguf)
  prompt_ids = tokenizer.encode("The capital of France is")
  logits = engine.prefill(prompt_ids)
  next_id = ML::GGUF::Inkling2Engine.greedy_token_id(logits)
  puts tokenizer.decode([next_id])
ensure
  engine.close
end
```

This example selects the CPU path and requires a compatible Inkling2 GGUF at
runtime. The model guide covers supported checkpoints and single-sequence
inference. The serving guide shows how to wrap the same engine in an HTTP
handler. [Inkling 2 inference](inkling2-inference.md) · [Embedded server](inkling2-serving.md#serving-classes)

## LlamaCpp bindings

`ML::LLM` is the llama.cpp FFI path and is separate from Cogni-ML's native
Crystal model engines. Import it with `require "ml/llm/llama"`. It links to
llama.cpp and ggml shared libraries; the current ABI guidance pins llama.cpp
`b10434`, so use the matching libraries described in
[Inference with llama.cpp](LLM.md#build-the-matching-libraries).

Call `ML::LLM.init` once before creating model objects. `Model.new(path,
n_gpu_layers = 99, use_mlock = false)` loads a model and provides vocabulary,
tokenization, detokenization, and chat-template methods. A `Context` can be
created through `model.create_context`; it owns decode state and a sampler.
`Generator.new(model, ...)` creates and owns a context and provides `ask`,
`ask_stream`, and `ask_stream_raw` generation methods. Free a generator (or its
context), then its model, and call `ML::LLM.cleanup` at shutdown. The explicit
cleanup path handles backend lifetime and frees any still-registered contexts
and models, but applications should keep the ownership order clear and avoid
using objects after `free`.

The binding guide shows how to build the matching shared libraries and stream
generation from a bounded context. [Inference with llama.cpp](LLM.md)

## Qwen35Engine contract

`ML::GGUF::Qwen35Engine` is the request/result boundary for the native Qwen text runtime. The
contract defines `GenerateRequest`, `ScoreLabelsRequest`, route/backend
identities, and `generate` / `score_labels`. `Qwen35NativeRuntime` is the
current native implementation and owns the model resources and mutable decode
state. Import both explicitly:

```crystal
require "ml/gguf/qwen35_engine_contract"
require "ml/gguf/qwen35_native_runtime"

runtime = ML::GGUF::Qwen35NativeRuntime.new(ARGV[0], 4096)
engine = ML::GGUF::Qwen35Engine.new(runtime)
begin
  message = ML::GGUF::Qwen35Engine::Message.new("user", "Hello")
  request = ML::GGUF::Qwen35Engine::GenerateRequest.new([message], 64)
  result = engine.generate(request)
  puts result.text
ensure
  engine.close
end
```

The native runtime requires a compatible model file and its selected native
backend resources; it is not a model-independent CPU-only guarantee. The
contract's backend and route checks are part of the API. See the
[Qwen 3.5 engine frontier](qwen35-engine-frontier.md) for admitted operations,
model constraints, and current verification scope.

## DRAMA 3 generation API

The portable native generator is `ML::Audio::Drama3::Generator` from
`require "ml/audio/drama3/generator"`. Its constructor is
`Generator.new(config : JSON::Any, store : WeightStore)`. Call
`generate(prompt : Array(Array(Int32)), max_frames = 160, seed = 0_u64,
temperature = 0.8, top_k = 30, top_p = 0.9)` once per generator; it returns a
`Generation` with `.frames`, `.stopped`, `.prompt_rows`, and `.codebooks`. The
generator rejects reuse after its backbone state advances. The checked-in
[generation example](../examples/drama3_generate.cr) shows checkpoint loading,
prompt encoding, and WAV output. The CPU `Generator` and `WeightStore` expose no
explicit `close` method; `WeightStore` retains mmap-backed tensor owners, whose
`MappedFile` unmaps at finalization. Keep the store alive while using the
generator.

`ML::Audio::Drama3::ResidentGenerator` is defined by
`require "ml/audio/drama3/generator_resident"` only when compiled on macOS with
`-Ddrama3_metal` (and without `-Dcpu_only`). Its constructor additionally
requires a resident `Context` and a cache capacity. The resident implementation
is an experimental route with separate queue/workspace lifetime rules; use
the [DRAMA native frontier](drama3-native-frontier.md) and
[Studio guide](drama3-studio.md) for its tested entrypoints and build command.

## Model and media class map

Choose an entry point and import for your model family. Checkpoint names,
weight formats, and first-run commands are in the v0.41.0 model inventory.
[Models added since v0.40.0](releases/v0.41.0.md#models-added-since-v0400)

| Family | Public entrypoint or classes | Scope and documentation |
| --- | --- | --- |
| Inkling 2 | Imports `ml/gguf/inkling2_engine` and `ml/gguf/inkling2_tokenizer`. `ML::GGUF::Inkling2Engine`, `Inkling2Tokenizer`, and `Inkling2Weights`. | Native Crystal generation. Set `dspark_path:` on the engine to load the optional greedy draft checkpoint on compatible Metal profiles. [Inference](inkling2-inference.md) · [HTTP serving](inkling2-serving.md) · [DSpark requirements](inkling2-serving.md#greedy-decode-and-dspark) |
| Qwen3.5 and Qwen3.8 | Imports `ml/gguf/qwen35_engine_contract` and `ml/gguf/qwen35_native_runtime`. `ML::GGUF::Qwen35Engine`, `Qwen35NativeRuntime`, `Qwen35Weights`, `Qwen35CPU`, `Qwen35Chat`, and `Qwen35Tokenizer`. | Native generation and prompt-state reuse for documented checkpoints. [Crystal example](#qwen35engine-contract) · [Engine and checkpoints](qwen35-engine-frontier.md) · [Prompt cache](qwen35-prompt-kv-cache.md) |
| Qwen3.6 MTP | Import `ml/gguf/qwen35_mtp`. `ML::GGUF::Qwen35MTPWeights`, `Qwen35GGUFMTPWeights`, and `Qwen35MTP`. | Experimental MTP weight loaders and draft primitives. [Checkpoint and benchmark matrix](../README.md#benchmark-against-llamacpp) |
| Gemma 4 12B IT | Imports `ml/gguf/gemma4_cpu`, `ml/gguf/gemma4_weights`, `ml/gguf/gemma4_chat`, and `ml/gguf/gemma4_metal`. `ML::GGUF::Gemma4Weights`, `Gemma4CPU`, `Gemma4Chat`, and `Gemma4Metal`. | CPU primitives and native Metal research routes. The energy-profile controller uses a separate llama.cpp server. [Layer-depth experiment](gemma4-layer-depth-experiment.md) · [Energy profiles](gemma4-energy-profiles.md) |
| DRAMA 3 audio | Import `ml/audio/drama3/generator`; `ML::Audio::Drama3::Generator`. Resident route: `ml/audio/drama3/generator_resident`; `ML::Audio::Drama3::ResidentGenerator` | Standard and resident generation require family-specific weights and setup. Resident API is compile-time gated to macOS Metal with `-Ddrama3_metal`; it requires a prepared resident context and is an experimental route. See [native frontier](drama3-native-frontier.md), [Studio](drama3-studio.md), and `make drama3_studio`. |
| Nomic embeddings | Import `ml/gguf/nomic_bert`; `ML::GGUF::NomicBertMoE` with F32 CPU or explicit Metal backend | GGUF embedding API; the native Metal route is documented in the [README](../README.md#native-metal-embeddings). |
| llama.cpp | Import `ml/llm/llama`; `ML::LLM::Model`, `Context`, `Generator` | FFI inference through ABI-matched llama.cpp and ggml libraries; see [build and inference guide](LLM.md). |
| Qwen3-VL-8B | Imports `ml/gguf/qwen3vl_text_reference` and `ml/gguf/qwen3vl_text_weights`. `ML::GGUF::Qwen3VLTextReference` and `Qwen3VLTextWeights`. | Text encoder reference and conditioning probes. [Reference source](../src/ml/models/qwen3vl/reference.cr) |
| Qwen2.5-VL-7B-Instruct | Imports `ml/gguf/qwen25_vl_weights`, `ml/gguf/qwen25_vl_embedding`, and `ml/gguf/qwen25_hy_nomas`. `ML::GGUF::Qwen25VLWeights` and `Qwen25VLEmbeddingPlan`. | Weights and Metal text-prefix and embedding components for video conditioning. [Hy-Nomas conditioning](qwen25-hy-nomas-frontier.md) |
| Qwen-Image 2.1 | Imports `ml/gguf/qwen_image21_weights`, `ml/gguf/qwen_image21_flow_match`, and `ml/gguf/qwen_image21_metal`. `ML::GGUF::QwenImage21Weights`, `QwenImage21LatentDenoiser`, and `QwenImage21MetalLayerStackBackend`. | The native DiT reads a prepared conditioning bundle and produces latents for the VAE. [Denoiser API and example](#qwen-image-21-denoiser) |
| Hy-Nomas | Imports `ml/video/hy_nomas_block` and `ml/video/hy_nomas_euler`. `ML::Video::HyNomasDualStreamBlock` and `HyNomasEulerPlan`. | Distilled DiT blocks and solver for the bounded native video preview. [First preview and timeline](releases/v0.41.0.md#hy-nomas) · [Native generator source](../examples/hy_nomas_generate.cr) |
| PixelUMM | Import `ml/video/pixelumm_generation`. `ML::Video::PixelUMMGeneration::Config` and `AssemblyPlan`. | Create decoder plans for Hy-Nomas latents using the prepared BF16 cache. [Prepared cache and decoder](hy-nomas-generation-frontier.md#first-completed-preview-2026-10-28) |
| DCAE-V | Imports `ml/video/dcae_v_decoder` and `ml/video/dcae_v_encoder`. `ML::Video::DCAEVDecoderPlan` and `DCAEVEncoderMPSPlanSet`. | Encode and decode video latents in experimental Metal workflows. [Decoder and encoder probes](dcae-v-decoder-frontier.md) |
| Wan2.2-S2V and UMT5 | Imports `ml/video/wan_t5` and `ml/video/metal_attention_mps`. `ML::Video::WanT5MPSPlans` and `WanAttentionMPSPlan`. | Text conditioning, attention, and reduced-geometry video probes. [T5 encoder](video-t5.md) · [Attention](video-attention-mps.md) · [Probe results](video-numerical-drift.md) |

Use `require "ml/gguf/<family entrypoint>"` for the compatibility imports shown
in source, or the model's direct `ml/models/...` source import when its guide
requires one. Native model paths can require a specific GGUF variant, external
assets, macOS frameworks, bridge objects, or compile-time flags. The model
guides and Makefile targets are authoritative for those requirements and for
which routes have been exercised.

### Qwen-Image 2.1 denoiser

Load the DiT with `ML::GGUF::QwenImage21Weights.from_gguf`. Read the Python
encoder's conditioning bundle with `QwenImage21ConditioningBundle` from
`ml/gguf/qwen_image21_conditioning_bundle`. The native example constructs a
`QwenImage21MetalLayerStackBackend`, calls `QwenImage21LatentDenoiser.run`,
and writes a latent bundle for the Python VAE. When embedding this path, close
the Metal backend before closing the model weights. [Crystal example](../scripts/qwen_image21_generate_latents.cr) ·
[Package quickstart](releases/v0.41.0.md#qwen-image-21)

## Resource ownership

- `Tensor` and `Variable` do not expose a public `close`; their backing buffers
  follow Crystal object lifetime. Tensor views may share storage.
- Close `GGUFFile` and `SafetensorsFile` explicitly. Do not retain mapped byte
  slices past reader closure.
- Close `Inkling2Engine` explicitly. It owns sequence state and engine
  resources, and closing it also closes its owned weights.
- Other model classes have family-specific ownership rules. For example,
  `Gemma4Weights` exposes `close`; follow the associated guide rather than
  assuming model weights are finalized automatically.
