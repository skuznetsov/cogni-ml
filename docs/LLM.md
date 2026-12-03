# Inference with llama.cpp

Use `ML::LLM` to load and generate from a GGUF supported by llama.cpp. The
bindings link to `libllama` and `libggml`. The Inkling 2 engine uses its own
backend and has a separate API. [Inkling 2 inference guide](inkling2-inference.md)

## Build the matching libraries

The bindings pass model and context parameter structs by value. Use the ABI
from llama.cpp `b10434` (`7e4c0a96880dae4fc4268ad441f8a6446bd5460a`). A successful
link only establishes that the library exports the required symbols. [Crystal FFI declaration](../src/ml/llm/llama_ffi.cr)

From the root of a Cogni-ML checkout, build shared libraries in a separate
llama.cpp checkout. You can also supply a directory with an existing build of
the same revision.

```sh
git clone --depth 1 --branch b10434 https://github.com/ggml-org/llama.cpp.git ../llama.cpp-b10434
cmake -S ../llama.cpp-b10434 -B ../llama.cpp-b10434/build \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF
cmake --build ../llama.cpp-b10434/build --target llama --parallel

export LLAMA_LIB_DIR="$(cd ../llama.cpp-b10434/build/bin && pwd)"
export CRYSTAL_PATH="$PWD/src:$(crystal env CRYSTAL_PATH)"
```

For an application with Cogni-ML installed as a shard, Crystal resolves the
import through the application's shard path. Use the matching shared libraries
at link time and when running the executable.

## Generate from a bounded context

Save this as `example.cr` and pass the path to a text-generation GGUF. The
example feeds a raw continuation prompt, with a 2,048-token context and a
32-token completion budget. `n_gpu_layers: 0` selects CPU inference in llama.cpp.

```crystal
require "ml/llm/llama"

ML::LLM.init
begin
  model = ML::LLM::Model.new(ARGV[0], n_gpu_layers: 0)
  begin
    generator = ML::LLM::Generator.new(model, n_ctx: 2_048)
    begin
      generator.ask_stream_raw("The capital of France is", max_tokens: 32,
        temperature: 0.0_f32) do |piece|
        print piece
      end
      puts
    ensure
      generator.free
    end
  ensure
    model.free
  end
ensure
  ML::LLM.cleanup
end
```

```sh
crystal build example.cr -o example \
  --link-flags="-L\"$LLAMA_LIB_DIR\" -Wl,-rpath,\"$LLAMA_LIB_DIR\""
./example /path/to/text-model.gguf
```

The flags select the matching build at link time and record its runtime search
path. This matters on machines with other versions of llama.cpp or ggml installed.

| Crystal API | When to use it |
|---|---|
| `ML::LLM.init` and `.cleanup` | Initialize llama.cpp once and clean it up after freeing models and contexts. |
| `ML::LLM::Model` | Own a loaded GGUF, tokenize text, detokenize IDs, or apply its chat template with `apply_chat_template`. |
| `ML::LLM::ChatMessage` | Supply content and roles to chat template formatting. |
| `ML::LLM::Generator` | Generate with a reusable context. `ask`, `ask_stream`, and `ask_stream_raw` reset the context for each request. |
| `ML::LLM::Context` | Drive evaluation, sampling, embeddings, and state save/load explicitly. `Model#create_context` constructs a context. |

For a model-specific chat template, pass an array of `ChatMessage` records to
`model.apply_chat_template` and send the returned prompt to the generator.
Copy logits or embeddings if you need them after the next evaluation or after
freeing the context. Keep the model alive while its generator or context is
in use. [Model and sampler class reference](API.md#llamacpp-bindings)
