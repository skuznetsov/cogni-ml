# Preserve both sides of the gate/up -> SwiGLU boundary.
require "./common"

private def chain(mm : Pipeline, act : Pipeline, slot : Slot, x16 : Buffer, y : Buffer, z : Buffer)
  cmd = Metal::CommandBuffer.new
  enc = Metal::ComputeEncoder.new(cmd)
  encode_project(enc, mm, slot, x16, y)
  enc.set_pipeline(act)
  enc.set_buffer(y, 0)
  enc.set_buffer(z, 1, Metal::BufferAccess::Write)
  enc.set_value(ROWS.to_u32, 2)
  enc.set_value((OUT // 2).to_u32, 3)
  enc.dispatch_1d(ROWS * OUT // 2, 256)
  enc.end_encoding
  cmd.commit_and_wait_gpu_elapsed_seconds * 1000.0
end

private def expand(pipeline : Pipeline, y16 : Buffer, y32 : Buffer)
  cmd = Metal::CommandBuffer.new
  enc = Metal::ComputeEncoder.new(cmd)
  enc.set_pipeline(pipeline)
  enc.set_buffer(y16, 0)
  enc.set_buffer(y32, 1, Metal::BufferAccess::Write)
  enc.set_value((ROWS * OUT).to_u32, 2)
  enc.dispatch_1d(ROWS * OUT, 256)
  enc.end_encoding
  cmd.commit_and_wait_gpu_elapsed_seconds
end

STDOUT.sync = true
weights_path, fixture, rounds_str, names_str = ARGV
manifest = load_manifest(fixture)
rounds = rounds_str.to_i
names = names_str.split(',')
raise "invalid handoff arms" unless names == %w(control half_output) && rounds > 0 && rounds.even?
lease = start_metal
a = Pipeline.new(KERNEL, File.read(File.join(__DIR__, "stock.metal")))
b = Pipeline.new(KERNEL, File.read(File.join(__DIR__, "half_output.metal")))
sa = Pipeline.new("qi21_swiglu", File.read(File.join(__DIR__, "swiglu.metal")))
sb = Pipeline.new("qi21_swiglu", File.read(File.join(__DIR__, "swiglu_half.metal")))
source = File.read(File.join(__DIR__, "convert.metal"))
down = Pipeline.new("qwen35_f32_to_f16", source)
up = Pipeline.new("qwen35_f16_to_f32", source)
{a, b, sa, sb, down, up}.each do |p|
  raise "wrong SIMD width or group size" unless p.thread_execution_width == 32 && p.max_total_threads_per_threadgroup >= 256
end
model = ML::GGUF::QwenImage21Weights.from_gguf(weights_path)
x = Buffer.new(INPUT_BYTES.to_i64)
x16 = Buffer.new((ROWS * WIDTH * 2).to_i64)
y = Buffer.new(OUTPUT_BYTES.to_i64)
y16 = Buffer.new((OUTPUT_BYTES // 2).to_i64)
z = Buffer.new((OUTPUT_BYTES // 2).to_i64)
ref = Bytes.new(OUTPUT_BYTES)
activated = Bytes.new(OUTPUT_BYTES // 2)
begin
  raise "wrong layer count" unless model.layers.size == 32
  order = [0, 15, 31]
  reverse = manifest["step_1_based"].as_i != 7
  order.reverse! if reverse
  order.each_with_index do |id, index|
    w = model.layers[id].gate_up
    check_weight(w)
    tag = "layer-%02d" % id
    load_tensor(fixture, tag + "-input.f32", manifest["files"], shared(x))
    load_tensor(fixture, tag + "-output.f32", manifest["files"], ref)
    slot = ML::GGUF::Qwen35Metal.weight_buffer_slot(w)
    convert(down, x, x16)
    test = ->(half : Bool, first : Bool) {
      shared(y).fill(0xff_u8)
      shared(y16).fill(0xff_u8)
      shared(z).fill(0xff_u8)
      ms = half ? chain(b, sb, slot, x16, y16, z) : chain(a, sa, slot, x16, y, z)
      expand(up, y16, y) if half # Separate command for byte checks only.
      verify_output(shared(y), ref)
      if first
        activated.copy_from(shared(z))
        values = Slice(Float32).new(activated.to_unsafe.as(Float32*), activated.size // 4)
        raise "invalid SwiGLU" unless values.all?(&.finite?) && values.any? { |v| v != 0 }
      else
        verify_output(shared(z), activated)
      end
      ms
    }
    test.call(false, true)
    puts({event: "stock", layer: tag, bytes: ref.size, swiglu_bytes: activated.size}.to_json)
    sequence = names.rotate(index * 3)
    sequence = sequence.reverse if reverse
    sequence.each_with_index do |name, i|
      test.call(name == "half_output", false)
      puts({event: "warm", layer: tag, name: name, exact: true, bytes: ref.size, swiglu_bytes: activated.size}.to_json)
      rounds.times do |round|
        letters = round.odd? != ((i + index).odd? != reverse) ? "BAAB" : "ABBA"
        times = letters.chars.map { |c| test.call(c == 'B' && name == "half_output", false) }
        puts({event: "group", layer: tag, name: name, round: round, order: letters,
              gpu_ms: times, bytes: ref.size, swiglu_bytes: activated.size}.to_json)
      end
    end
  end
  puts({event: "completed", step: manifest["step_1_based"], layers: order, rounds: rounds, names: names}.to_json)
ensure
  x.release
  x16.release
  y.release
  y16.release
  z.release
  model.close
  lease.close
end
