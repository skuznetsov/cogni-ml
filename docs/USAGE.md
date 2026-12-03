# Cogni-ML usage

Cogni-ML exposes a small tensor/autograd/NN API through `require "ml"`. Model
readers and native model families have explicit imports so a core program does
not load every model stack. See the [API guide](API.md) for the class map,
resource lifetimes, and model-specific entrypoints.

## Core quick start

On a CPU-only setup, compile a program with `-Dcpu_only`. From the repository
root, add `src` to `CRYSTAL_PATH` as shown below:

```crystal
require "ml"

device = ML::Tensor::Device::CPU
x = ML::Tensor.from_array([[1_f32, 2_f32], [3_f32, 4_f32]])
v = ML::Autograd::Variable.from_tensor(x, requires_grad: true)

layer = ML::NN::Linear.new(2, 1, device: device)
prediction = layer.forward(v)
loss = (prediction * prediction).mean
loss.backward

puts "loss=#{loss.item}"
puts "weight gradient available: #{!layer.weight.grad.nil?}"
```

From the repository root, run a local file named `example.cr` with:

```sh
CRYSTAL_PATH="$PWD/src:$(crystal env CRYSTAL_PATH)" crystal run -Dcpu_only example.cr
```

The `cpu_only` flag sets `Tensor.default_device` to CPU and excludes the core
Metal path. Without it, the default tensor device is GPU. Core GPU builds on
macOS use the Metal bridge; `make build` compiles and links it, while
`make build_cpu` builds the core facade without Metal. These targets do not
build every model-specific backend.

## Training loop

Trainable layers expose `parameters`; pass those variables to an optimizer,
clear gradients before each step, backpropagate a scalar loss, then update:

```crystal
require "ml"

device = ML::Tensor::Device::CPU
x = ML::Autograd::Variable.from_tensor(
  ML::Tensor.from_array([[1_f32, 0_f32], [0_f32, 1_f32]])
)
target = ML::Autograd::Variable.from_tensor(
  ML::Tensor.from_array([[1_f32], [0_f32]])
)

norm = ML::NN::LayerNorm.new(2, device: device)
linear = ML::NN::Linear.new(2, 1, device: device)
optimizer = ML::Optim::Adam.new(norm.parameters + linear.parameters, lr: 0.01_f32)

3.times do
  optimizer.zero_grad
  prediction = linear.forward(norm.forward(x))
  error = prediction - target
  loss = (error * error).mean
  loss.backward
  optimizer.step
  puts loss.item
end
```

`backward` without an explicit upstream gradient expects a one-element result.
Autograd is implemented by `ML::Autograd::Variable`; a `Tensor` alone does not
record an operation graph. See [API details](API.md#tensor-autograd-nn-and-optim).

## LayerNorm and MLP

```crystal
require "ml"

device = ML::Tensor::Device::CPU
x = ML::Autograd::Variable.rand(4, 8, device: device)
norm = ML::NN::LayerNorm.new(8, device: device)
mlp = ML::NN::MLP.new(8, 16, 8, device: device)

output = mlp.forward(norm.forward(x))
puts output.data.shape
```

## Multi-head attention

```crystal
require "ml"

device = ML::Tensor::Device::CPU
x = ML::Autograd::Variable.rand(2, 4, 8, device: device)
attention = ML::NN::MultiHeadAttention.new(8, 2, device: device)

output = attention.self_attention(x)
puts output.data.shape
```

Attention autograd uses the CPU path; the GPU attention path is inference-only.

## ViT encoder

```crystal
require "ml"

device = ML::Tensor::Device::CPU
image = ML::Autograd::Variable.rand(1, 3, 32, 32, device: device)
vit = ML::NN::ViTEncoder.new(
  img_size: 32, patch_size: 8, embed_dim: 64, depth: 2,
  num_heads: 4, device: device
)

sequence = vit.forward(image)
puts sequence.data.shape
```

## llama.cpp inference

For GGUF inference through the llama.cpp FFI, see the [LlamaCpp API
reference](API.md#llamacpp-bindings) and [llama.cpp build and inference
guide](LLM.md). This backend is separate from the native Crystal model
entrypoints.

## Model and file APIs

Model imports are opt-in. Start at the [API class map](API.md#model-and-media-class-map)
to choose a family and the appropriate guide. The native Inkling2 API can be
used directly in Crystal; its HTTP server and request contract are described in
[Inkling2 serving](inkling2-serving.md). Model generation and media paths may
need model files, platform frameworks, native bridge objects, or external
assets; the family guides identify those requirements and distinguish tested
routes from experimental probes.

## Environment variables

- `GS_BUFFER_POOL_MAX_CACHED` limits the cached Metal buffer count.
- `GS_BUFFER_POOL_MAX_BUFFER_BYTES` caps an individual pooled buffer size.
- `GS_BUFFER_POOL_MAX_BYTES` caps total pooled buffer bytes.
- `GS_PURGEABLE_POOL` controls Metal purgeable state (`empty`, `volatile`, or
  `off`).
- `GS_ATTN_RESHAPE_CPU` forces CPU attention reshaping.
- `GS_PATCH_EMBED_CPU` forces CPU patch embedding.
