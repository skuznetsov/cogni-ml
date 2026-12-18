# Compare Q5_K MM128 input-first projections on saved native gate/up inputs.
require "digest/sha256"
require "json"
require "src/ml/gguf/qwen_image21_weights"
require "src/ml/gguf/qwen_image21_metal"
require "src/ml/metal/process_lease"

private alias Metal = ML::Metal
private alias Buffer = ML::MetalBuffer
private alias Pipeline = ML::Metal::ComputePipeline
private alias Weight = ML::GGUF::QuantWeight
private alias Slot = Tuple(Buffer, Int64)

WIDTH        =  4096
ROWS         =  4096
OUT          = 24576
BLOCKS       = WIDTH // 256
BLOCK_BYTES  = 176
WEIGHT_BYTES = OUT * BLOCKS * BLOCK_BYTES
INPUT_BYTES  = ROWS * WIDTH * sizeof(Float32)
OUTPUT_BYTES = ROWS * OUT * sizeof(Float32)
KERNEL       = "simd_mm_q5k_f32out_wide128_input_first"

private def shared(buf : Buffer) : Bytes
  raise "invalid shared buffer" unless buf.valid? && buf.storage_mode.shared?
  Bytes.new(buf.contents.as(UInt8*), buf.size.to_i32)
end

private def check_weight(w : Weight)
  raise "wrong checkpoint geometry" unless w.type.q5_k? && w.in_dim == WIDTH &&
                                           w.out_dim == OUT && w.raw.size == WEIGHT_BYTES
end

# Walk original GGUF rows and superblocks independently of packer thread IDs.
private def check_packing(raw : Bytes, packed : Bytes)
  raise "wrong weight size" unless packed.size == raw.size == WEIGHT_BYTES
  OUT.times do |row|
    channel = row % 64
    BLOCKS.times do |block|
      src = (row * BLOCKS + block) * BLOCK_BYTES
      tile = ((row // 64) * BLOCKS + block) * (64 * BLOCK_BYTES)
      BLOCK_BYTES.times do |byte|
        dst = tile + (byte < 4 ? (byte // 2) * 128 + 2 * channel + byte % 2 : byte * 64 + channel)
        if raw[src + byte] != packed[dst]
          raise "packed byte changed at row=#{row} block=#{block} byte=#{byte}"
        end
      end
    end
  end
end

private def encode_pack(enc : Metal::ComputeEncoder, pipeline : Pipeline, slot : Slot, dest : Buffer)
  enc.set_pipeline(pipeline)
  enc.set_buffer(slot[0], 0, offset: slot[1])
  enc.set_buffer(dest, 1, Metal::BufferAccess::Write)
  enc.dispatch_threadgroups({WEIGHT_BYTES // 64 // 128, 1, 1}, {128, 1, 1})
end

private def pack(pipeline : Pipeline, slot : Slot, dest : Buffer) : Float64
  cmd = Metal::CommandBuffer.new
  enc = Metal::ComputeEncoder.new(cmd)
  encode_pack(enc, pipeline, slot, dest)
  enc.end_encoding
  cmd.commit_and_wait_gpu_elapsed_seconds * 1000.0
end

private def convert(pipeline : Pipeline, src : Buffer, dest : Buffer) : Float64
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

private def encode_project(enc : Metal::ComputeEncoder, pipeline : Pipeline, slot : Slot, x16 : Buffer, y : Buffer)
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

private def project(pipeline : Pipeline, slot : Slot, x16 : Buffer, y : Buffer) : Float64
  cmd = Metal::CommandBuffer.new
  enc = Metal::ComputeEncoder.new(cmd)
  encode_project(enc, pipeline, slot, x16, y)
  enc.end_encoding
  cmd.commit_and_wait_gpu_elapsed_seconds * 1000.0
end

private def pack_project(packer : Pipeline, raw : Slot, packed : Buffer, pipeline : Pipeline,
                         x16 : Buffer, y : Buffer) : Float64
  cmd = Metal::CommandBuffer.new
  enc = Metal::ComputeEncoder.new(cmd)
  encode_pack(enc, packer, raw, packed)
  encode_project(enc, pipeline, {packed, 0_i64}, x16, y)
  enc.end_encoding
  cmd.commit_and_wait_gpu_elapsed_seconds * 1000.0
end

private def verify_output(actual : Bytes, ref : Bytes)
  return if actual == ref
  raise "output mismatch in size" unless actual.size == ref.size
  actual.each_with_index do |v, i|
    raise "output mismatch at byte #{i}" unless v == ref[i]
  end
  raise "output mismatch"
end

private def load_tensor(dir : String, name : String, sha : JSON::Any, bytes : Bytes)
  path = File.join(dir, name)
  raise "truncated tensor #{name}" unless File.size(path) == bytes.size
  File.open(path) { |f| f.read_fully(bytes) }
  raise "bad hash #{name}" unless Digest::SHA256.hexdigest(bytes) == sha[name].as_s
  values = Slice(Float32).new(bytes.to_unsafe.as(Float32*), bytes.size // sizeof(Float32))
  raise "invalid tensor #{name}" unless values.all?(&.finite?) && values.any? { |v| v != 0 }
end

private def check_controls(raw : Bytes, packed : Bytes, ref : Bytes, scratch : Bytes)
  # d, dmin, scales, qh and qs each have a distinct byte range.
  [0, 2 * 64, 4 * 64, 16 * 64, 48 * 64].each do |i|
    packed[i] ^= 1_u8
    rejected = false
    begin
      check_packing(raw, packed)
    rescue ex
      raise ex unless ex.message.to_s.includes?("packed byte changed")
      rejected = true
    ensure
      packed[i] ^= 1_u8
    end
    raise "bad packed input accepted" unless rejected
  end
  scratch.copy_from(ref)
  scratch[-1] ^= 1_u8
  begin
    verify_output(scratch, ref)
  rescue ex
    raise ex unless ex.message.to_s.includes?("output mismatch")
    return
  end
  raise "bad result accepted"
end

private def run_case(tag : String, raw_slot : Slot, packed_slot : Slot, x16 : Buffer, y : Buffer,
                     ref : Bytes, a : Pipeline, b : Pipeline, packer : Pipeline, reverse : Bool, dest : String)
  actual = shared(y)
  # Keep the stale-buffer challenge out of the timed groups. A missing pack
  # or an early projection would otherwise see the previous valid matrix.
  shared(packed_slot[0]).fill(0xff_u8)
  actual.fill(0xff_u8)
  pack_project(packer, raw_slot, packed_slot[0], b, x16, y)
  verify_output(actual, ref)
  puts({event: "fresh_pack", layer: tag, verified_bytes: actual.size}.to_json)

  orders = reverse ? %w(BA CAAC BAAB ABBA BAAB ABBA ACCA PAAP APPA) : %w(AB ACCA ABBA BAAB ABBA BAAB CAAC APPA PAAP)
  orders.each_with_index do |order, cycle|
    times = order.chars.map do |arm|
      actual.fill(0xff_u8)
      ms = case arm
           when 'B'
             project(b, packed_slot, x16, y)
           when 'P'
             pack_project(packer, raw_slot, packed_slot[0], b, x16, y)
           else # A and C use the identical stock pipeline.
             project(a, raw_slot, x16, y)
           end
      verify_output(actual, ref)
      if cycle == 0 && arm == 'B'
        File.write(File.join(dest, tag + "-output.f32"), actual)
      end
      ms
    end
    puts({event: "projection", layer: tag, op: "gate_up", cycle: cycle, order: order, gpu_ms: times,
          verified_bytes_per_dispatch: actual.size}.to_json)
  end
end

STDOUT.sync = true
weights_path, fixture, dest = ARGV
manifest = JSON.parse(File.read(File.join(fixture, "manifest.json")))
raise "unverified saved input" unless manifest["updated_step_byte_parity"].as_bool &&
                                      manifest["shapes"]["input"].as_a.map(&.as_i) == [ROWS, WIDTH] &&
                                      manifest["shapes"]["output"].as_a.map(&.as_i) == [ROWS, OUT] &&
                                      manifest["tensor"].as_s == "gate_up" &&
                                      manifest["weight_type"].as_s == "Q5_K" &&
                                      manifest["layers"].as_a.map(&.as_i) == [0, 15, 31]
sha = manifest["files"]
Dir.mkdir(dest)
lease = Metal::ProcessLease.acquire
raise "Metal unavailable" unless Metal::Device.available?
Metal::Device.init!
raise "expected M2 Max" unless Metal::Device.instance.name == "Apple M2 Max"
a = Pipeline.new(KERNEL, File.read(File.join(__DIR__, "baseline.metal")))
b = Pipeline.new(KERNEL, File.read(File.join(__DIR__, "vec4.metal")))
packer = Pipeline.new("qi21_pack_q5k_channels4", File.read(File.join(__DIR__, "pack.metal")))
converter = Pipeline.new("qwen35_f32_to_f16", File.read(File.join(__DIR__, "convert.metal")))
{a, b, packer, converter}.each do |p|
  raise "unexpected lane count" unless p.thread_execution_width == 32
end
raise "insufficient threadgroup size" unless a.max_total_threads_per_threadgroup >= 256 &&
                                             b.max_total_threads_per_threadgroup >= 256 &&
                                             packer.max_total_threads_per_threadgroup >= 128 &&
                                             converter.max_total_threads_per_threadgroup >= 256
model = ML::GGUF::QwenImage21Weights.from_gguf(weights_path)
packed = Buffer.new(WEIGHT_BYTES.to_i64)
x = Buffer.new(INPUT_BYTES.to_i64)
x16 = Buffer.new((ROWS * WIDTH * 2).to_i64)
y = Buffer.new(OUTPUT_BYTES.to_i64)
ref = Bytes.new(OUTPUT_BYTES)
begin
  raise "wrong layer count" unless model.layers.size == 32
  packed_slot = {packed, 0_i64}
  order = [0, 15, 31]
  reverse = manifest["step_1_based"].as_i != 7
  order.reverse! if reverse
  order.each_with_index do |layer_id, layer_index|
    w = model.layers[layer_id].gate_up
    check_weight(w)
    tag = "layer-%02d" % layer_id
    load_tensor(fixture, tag + "-input.f32", sha, shared(x))
    load_tensor(fixture, tag + "-output.f32", sha, ref)
    raw_slot = ML::GGUF::Qwen35Metal.weight_buffer_slot(w)
    conversion_ms = convert(converter, x, x16)
    puts({event: "convert", layer: tag, gpu_ms: conversion_ms}.to_json)
    shared(packed).fill(0xa5_u8)
    first = pack(packer, raw_slot, packed)
    check_packing(w.raw, shared(packed))
    if layer_index == 0
      check_controls(w.raw, shared(packed), ref, shared(y))
      puts({event: "rejected_corruption", cases: ["d", "dmin", "scales", "qh", "qs", "last_output_bit"]}.to_json)
    end
    warm = Array(Float64).new(4) { pack(packer, raw_slot, packed) }
    check_packing(w.raw, shared(packed))
    puts({event: "pack", layer: tag, op: "gate_up", first_ms: first, warm_ms: warm,
          bytes: WEIGHT_BYTES, digest: Digest::SHA256.hexdigest(shared(packed))}.to_json)
    run_case(tag, raw_slot, packed_slot, x16, y, ref, a, b, packer, layer_index.odd? != reverse, dest)
  end
  puts({event: "completed", tensors: 3, compared: 3 * 35, step: manifest["step_1_based"]}.to_json)
ensure
  x.release
  x16.release
  y.release
  packed.release
  model.close
  lease.close
end
