require "digest/sha256"
require "json"
require "src/ml/gguf/qwen_image21_weights"
require "src/ml/gguf/qwen_image21_metal"
require "src/ml/metal/process_lease"

alias Metal = ML::Metal
alias Buffer = ML::MetalBuffer
alias Pipeline = ML::Metal::ComputePipeline
alias Weight = ML::GGUF::QuantWeight
alias Slot = Tuple(Buffer, Int64)

WIDTH        =  4096
ROWS         =  4096
OUT          = 24576
BLOCKS       = WIDTH // 256
BLOCK_BYTES  = 176
WEIGHT_BYTES = OUT * BLOCKS * BLOCK_BYTES
INPUT_BYTES  = ROWS * WIDTH * sizeof(Float32)
OUTPUT_BYTES = ROWS * OUT * sizeof(Float32)
KERNEL       = "simd_mm_q5k_f32out_wide128_input_first"

def shared(buf : Buffer) : Bytes
  raise "invalid shared buffer" unless buf.valid? && buf.storage_mode.shared?
  Bytes.new(buf.contents.as(UInt8*), buf.size.to_i32)
end

def check_weight(w : Weight)
  raise "wrong checkpoint geometry" unless w.type.q5_k? && w.in_dim == WIDTH &&
                                           w.out_dim == OUT && w.raw.size == WEIGHT_BYTES
end

def convert(pipeline : Pipeline, src : Buffer, dest : Buffer) : Float64
  cmd = Metal::CommandBuffer.new
  enc = Metal::ComputeEncoder.new(cmd)
  enc.set_pipeline(pipeline)
  enc.set_buffer(src, 0)
  enc.set_buffer(dest, 1, Metal::BufferAccess::Write)
  enc.set_value((ROWS * WIDTH).to_u32, 2)
  enc.dispatch_1d(ROWS * WIDTH, 256)
  enc.end_encoding
  cmd.commit_and_wait_gpu_elapsed_seconds * 1000.0
end

def encode_project(enc : Metal::ComputeEncoder, pipeline : Pipeline, slot : Slot, x16 : Buffer, y : Buffer)
  enc.set_pipeline(pipeline)
  enc.set_buffer(slot[0], 0, offset: slot[1])
  enc.set_buffer(x16, 1)
  enc.set_buffer(y, 2, Metal::BufferAccess::Write)
  enc.set_value(WIDTH.to_u32, 3)
  enc.set_value(OUT.to_u32, 4)
  enc.set_value(ROWS.to_u32, 5)
  enc.set_threadgroup_memory(24576, 0)
  enc.dispatch_threadgroups({ROWS // 128, OUT // 64, 1}, {256, 1, 1})
end

def project(pipeline : Pipeline, slot : Slot, x16 : Buffer, y : Buffer) : Float64
  cmd = Metal::CommandBuffer.new
  enc = Metal::ComputeEncoder.new(cmd)
  encode_project(enc, pipeline, slot, x16, y)
  enc.end_encoding
  cmd.commit_and_wait_gpu_elapsed_seconds * 1000.0
end

def verify_output(actual : Bytes, ref : Bytes)
  return if actual == ref
  raise "output mismatch in size" unless actual.size == ref.size
  actual.each_with_index do |v, i|
    raise "output mismatch at byte #{i}" unless v == ref[i]
  end
  raise "output mismatch"
end

def load_tensor(dir : String, name : String, sha : JSON::Any, bytes : Bytes)
  path = File.join(dir, name)
  raise "truncated tensor #{name}" unless File.size(path) == bytes.size
  File.open(path) { |f| f.read_fully(bytes) }
  raise "bad hash #{name}" unless Digest::SHA256.hexdigest(bytes) == sha[name].as_s
  values = Slice(Float32).new(bytes.to_unsafe.as(Float32*), bytes.size // sizeof(Float32))
  raise "invalid tensor #{name}" unless values.all?(&.finite?) && values.any? { |v| v != 0 }
end

def load_manifest(fixture : String)
  manifest = JSON.parse(File.read(File.join(fixture, "manifest.json")))
  raise "unverified saved input" unless manifest["updated_step_byte_parity"].as_bool &&
                                        manifest["shapes"]["input"].as_a.map(&.as_i) == [ROWS, WIDTH] &&
                                        manifest["shapes"]["output"].as_a.map(&.as_i) == [ROWS, OUT] &&
                                        manifest["tensor"].as_s == "gate_up" &&
                                        manifest["weight_type"].as_s == "Q5_K" &&
                                        manifest["layers"].as_a.map(&.as_i) == [0, 15, 31]
  manifest
end

def start_metal
  lease = Metal::ProcessLease.acquire
  raise "Metal unavailable" unless Metal::Device.available?
  Metal::Device.init!
  raise "expected M2 Max" unless Metal::Device.instance.name == "Apple M2 Max"
  lease
end
