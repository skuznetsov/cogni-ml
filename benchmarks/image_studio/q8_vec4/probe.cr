# Isolate interleaved Q8 weights on saved native projection inputs.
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

WIDTH     = 4096
ELEMENTS  = WIDTH * WIDTH
ACT_BYTES = ELEMENTS * sizeof(Float32)
Q8_BYTES  = ELEMENTS // 32 * 34
KERNEL    = "qi21_q8_0_register_reuse4x8_static_matmul"

private def shared(buf : Buffer) : Bytes
  raise "invalid shared buffer" unless buf.valid? && buf.storage_mode.shared?
  Bytes.new(buf.contents.as(UInt8*), buf.size.to_i32)
end

private def check_weight(w : Weight)
  raise "wrong checkpoint geometry" unless w.type.q8_0? && w.in_dim == WIDTH &&
                                           w.out_dim == WIDTH && w.raw.size == Q8_BYTES
end

# Independently walk original GGUF rows rather than the packer's linear thread IDs.
private def check_packing(raw : Bytes, packed : Bytes)
  raise "wrong weight size" unless packed.size == raw.size == Q8_BYTES
  WIDTH.times do |row|
    channel = row % 4
    (WIDTH // 32).times do |k|
      src = (row * (WIDTH // 32) + k) * 34
      block = (row // 4) * (WIDTH // 32) + k
      scale = ELEMENTS + block * 8 + channel * 2
      unless raw[src] == packed[scale] && raw[src + 1] == packed[scale + 1]
        raise "scale bits changed at row=#{row} k=#{k}"
      end
      32.times do |lane|
        if raw[src + 2 + lane] != packed[block * 128 + lane * 4 + channel]
          raise "quant changed at row=#{row} k=#{k} lane=#{lane}"
        end
      end
    end
  end
end

private def pack(pipeline : Pipeline, slot : Slot, dest : Buffer) : Float64
  cmd = Metal::CommandBuffer.new
  enc = Metal::ComputeEncoder.new(cmd)
  enc.set_pipeline(pipeline)
  enc.set_buffer(slot[0], 0, offset: slot[1])
  enc.set_buffer(dest, 1, Metal::BufferAccess::Write)
  enc.dispatch_threadgroups({ELEMENTS // (4 * 128), 1, 1}, {128, 1, 1})
  enc.end_encoding
  cmd.commit_and_wait_gpu_elapsed_seconds * 1000.0
end

private def project(pipeline : Pipeline, slot : Slot, x : Buffer, y : Buffer) : Float64
  cmd = Metal::CommandBuffer.new
  enc = Metal::ComputeEncoder.new(cmd)
  enc.set_pipeline(pipeline)
  enc.set_buffer(slot[0], 0, offset: slot[1])
  enc.set_buffer(x, 1)
  enc.set_buffer(y, 2, Metal::BufferAccess::Write)
  enc.set_value(WIDTH.to_u32, 3)
  enc.set_value(WIDTH.to_u32, 4)
  enc.set_value(WIDTH.to_u32, 5)
  enc.dispatch_threadgroups({WIDTH // 16, WIDTH // 8, 1}, {128, 1, 1})
  enc.end_encoding
  cmd.commit_and_wait_gpu_elapsed_seconds * 1000.0
end

private def verify_output(actual : Bytes, ref : Bytes)
  return if actual == ref
  actual.each_with_index do |v, i|
    raise "output mismatch at byte #{i}" unless v == ref[i]
  end
  raise "output mismatch in size"
end

private def load_tensor(dir, name, sha, bytes : Bytes)
  path = File.join(dir, name)
  raise "truncated tensor #{name}" unless File.size(path) == bytes.size == ACT_BYTES
  File.open(path) { |f| f.read_fully(bytes) }
  raise "bad hash #{name}" unless Digest::SHA256.hexdigest(bytes) == sha[name].as_s
  values = Slice(Float32).new(bytes.to_unsafe.as(Float32*), ELEMENTS)
  raise "invalid tensor #{name}" unless values.all?(&.finite?) && values.any? { |v| v != 0 }
end

private def check_controls(raw, packed, ref)
  # Demonstrate that a one-bit quant, scale or output mutation cannot pass.
  [3, ELEMENTS + 3].each do |i|
    packed[i] ^= 1_u8
    rejected = false
    begin
      check_packing(raw, packed)
    rescue ex
      raise ex unless ex.message.to_s.includes?("changed at")
      rejected = true
    ensure
      packed[i] ^= 1_u8
    end
    raise "bad packed input accepted" unless rejected
  end
  test = ref.dup
  test[-1] ^= 1_u8
  begin
    verify_output(test, ref)
  rescue ex
    raise ex unless ex.message.to_s.includes?("output mismatch")
    return
  end
  raise "bad result accepted"
end

private def run_case(tag, name, raw_slot, packed_slot, x, y, ref, a, b, reverse, dest)
  actual = shared(y)
  orders = ["AB", "ACCA", "ABBA", "BAAB", "ABBA", "BAAB", "CAAC"]
  # A/C duplicate the same control. Every measured four-run group is balanced.
  orders.each_with_index do |seq, cycle|
    order = reverse ? seq.tr("ABC", (cycle == 1 || cycle == 6) ? "CBA" : "BAC") : seq
    times = order.chars.map do |arm|
      actual.fill(0xff_u8)
      ms = arm == 'B' ? project(b, packed_slot, x, y) : project(a, raw_slot, x, y)
      verify_output(actual, ref)
      if cycle == 0 && arm == 'B'
        File.write(File.join(dest, tag + "-" + name + "-output.f32"), actual)
      end
      ms
    end
    puts({event: "projection", layer: tag, op: name, cycle: cycle, order: order, gpu_ms: times,
          verified_bytes_per_dispatch: actual.size}.to_json)
  end
end

STDOUT.sync = true
weights_path, fixture, dest = ARGV
manifest = JSON.parse(File.read(File.join(fixture, "manifest.json")))
raise "unverified saved input" unless manifest["updated_step_byte_parity"].as_bool &&
                                      manifest["shape"].as_a.map(&.as_i) == [WIDTH, WIDTH]
sha = manifest["files"]
Dir.mkdir(dest)
lease = Metal::ProcessLease.acquire
raise "Metal unavailable" unless Metal::Device.available?
Metal::Device.init!
raise "expected M2 Max" unless Metal::Device.instance.name == "Apple M2 Max"
a = Pipeline.new(KERNEL, File.read(File.join(__DIR__, "baseline.metal")))
b = Pipeline.new(KERNEL, File.read(File.join(__DIR__, "vec4.metal")))
packer = Pipeline.new("qi21_pack_q8_channels4", File.read(File.join(__DIR__, "pack.metal")))
{a, b, packer}.each do |p|
  raise "unexpected lane count" unless p.thread_execution_width == 32 && p.max_total_threads_per_threadgroup >= 128
end
model = ML::GGUF::QwenImage21Weights.from_gguf(weights_path)
packed = Buffer.new(Q8_BYTES.to_i64)
x = Buffer.new(ACT_BYTES.to_i64)
y = Buffer.new(ACT_BYTES.to_i64)
ref = Bytes.new(ACT_BYTES)
begin
  raise "wrong layer count" unless model.layers.size == 32
  packed_slot = {packed, 0_i64}
  order = [0, 15, 31]
  reverse = manifest["step_1_based"].as_i != 7
  order.reverse! if reverse
  order.each_with_index do |layer_id, layer_index|
    layer = model.layers[layer_id]
    tag = "layer-%02d" % layer_id
    projections = [{"q", layer.to_q}, {"k", layer.to_k}, {"out", layer.to_out}]
    projections.reverse! if reverse
    projections.each_with_index do |(name, w), op_index|
      check_weight(w)
      input = name == "out" ? "out" : "qk"
      load_tensor(fixture, tag + "-" + input + "-input.f32", sha, shared(x))
      load_tensor(fixture, tag + "-" + name + "-output.f32", sha, ref)
      raw_slot = ML::GGUF::Qwen35Metal.weight_buffer_slot(w)
      shared(packed).fill(0xa5_u8)
      first = pack(packer, raw_slot, packed)
      check_packing(w.raw, shared(packed))
      if layer_index == 0 && op_index == 0
        check_controls(w.raw, shared(packed), ref)
        puts({event: "rejected_corruption", cases: ["quant", "scale", "last_output_bit"]}.to_json)
      end
      warm = Array(Float64).new(4) { pack(packer, raw_slot, packed) }
      check_packing(w.raw, shared(packed))
      puts({event: "pack", layer: tag, op: name, first_ms: first, warm_ms: warm,
            bytes: Q8_BYTES, digest: Digest::SHA256.hexdigest(shared(packed))}.to_json)
      run_case(tag, name, raw_slot, packed_slot, x, y, ref, a, b,
        (layer_index + op_index).odd? != reverse, dest)
    end
  end
  puts({event: "completed", tensors: 9, compared: 9 * 26, step: manifest["step_1_based"]}.to_json)
ensure
  x.release
  y.release
  packed.release
  model.close
  lease.close
end
