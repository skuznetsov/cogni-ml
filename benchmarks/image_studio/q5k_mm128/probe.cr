# Native saved-input MM128 probe. The driver copies common.cr next to this file.
require "./common"

DIAGNOSTICS = %w(mma_half mma_extra raw_bytes reuse_two)

# Skip or repeat every other 8x8 output fragment. Each input and weight
# fragment still contributes to two or more retained products per K8.
# Verify the unaffected checkerboard separately from the changed cells.
private def check_diagnostic(name : String, actual : Bytes, ref : Bytes)
  raise "diagnostic was a no-op" if actual == ref
  values = Slice(Float32).new(actual.to_unsafe.as(Float32*), actual.size // 4)
  raise "invalid diagnostic output" unless values.all?(&.finite?) && values.any? { |v| v != 0 }
  return unless name.starts_with?("mma_")
  zero = Bytes.new(32)
  changed = 0
  ROWS.times do |r|
    (OUT // 8).times do |c|
      offset = (r * OUT + c * 8) * 4
      tile = actual[offset, 32]
      if ((r // 8 + c) & 1) == 0
        raise "retained MMA mismatch" unless tile == ref[offset, 32]
      elsif name == "mma_half"
        raise "skipped MMA is nonzero" unless tile == zero
      elsif tile != ref[offset, 32]
        changed += 1
      end
    end
  end
  raise "MMA repetition ineffective" if name == "mma_extra" && changed < ROWS * OUT // 32
end

private def measure(tag : String, name : String, a : Pipeline, b : Pipeline, slot : Slot,
                    x16 : Buffer, y : Buffer, ref : Bytes, scratch : Bytes, reverse : Bool, rounds : Int32)
  actual = shared(y)
  diagnostic = DIAGNOSTICS.includes?(name)
  actual.fill(0xff_u8)
  project(b, slot, x16, y)
  if diagnostic
    check_diagnostic(name, actual, ref)
    scratch.copy_from(actual)
  else
    verify_output(actual, ref)
  end
  puts({event: "warm", layer: tag, name: name, exact: !diagnostic, bytes: actual.size}.to_json)
  rounds.times do |round|
    order = round.odd? != reverse ? "BAAB" : "ABBA"
    times = order.chars.map do |letter|
      stock = letter == 'A'
      actual.fill(0xff_u8)
      ms = project(stock ? a : b, slot, x16, y)
      verify_output(actual, stock || !diagnostic ? ref : scratch)
      ms
    end
    puts({event: "group", layer: tag, name: name, round: round, order: order,
          gpu_ms: times, bytes: actual.size}.to_json)
  end
end

STDOUT.sync = true
weights_path, fixture, rounds_str, names_str = ARGV
manifest = load_manifest(fixture)
names = names_str.split(',')
rounds = rounds_str.to_i
raise "invalid replay schedule" unless rounds > 0 && rounds.even? && names.uniq == names && names.includes?("control")
lease = start_metal
a = Pipeline.new(KERNEL, File.read(File.join(__DIR__, "stock.metal")))
variants = names.to_h do |name|
  kernel = name == "c64_t16" ? KERNEL + "_c64t16" : KERNEL
  {name, name == "control" ? a : Pipeline.new(kernel, File.read(File.join(__DIR__, name + ".metal")))}
end
converter = Pipeline.new("qwen35_f32_to_f16", File.read(File.join(__DIR__, "convert.metal")))
(variants.values + [converter]).each do |p|
  raise "wrong SIMD width or group size" unless p.thread_execution_width == 32 && p.max_total_threads_per_threadgroup >= 256
end
model = ML::GGUF::QwenImage21Weights.from_gguf(weights_path)
x = Buffer.new(INPUT_BYTES.to_i64)
x16 = Buffer.new((ROWS * WIDTH * 2).to_i64)
y = Buffer.new(OUTPUT_BYTES.to_i64)
ref = Bytes.new(OUTPUT_BYTES)
scratch = Bytes.new(OUTPUT_BYTES)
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
    convert(converter, x, x16)
    shared(y).fill(0xff_u8)
    project(a, slot, x16, y)
    verify_output(shared(y), ref)
    puts({event: "stock", layer: tag, bytes: ref.size}.to_json)
    sequence = names.rotate(index * 3)
    sequence = sequence.reverse if reverse
    sequence.each_with_index do |name, i|
      measure(tag, name, a, variants[name], slot, x16, y, ref, scratch, (i + index).odd? != reverse, rounds)
    end
  end
  puts({event: "completed", step: manifest["step_1_based"], layers: order, rounds: rounds, names: names}.to_json)
ensure
  x.release
  x16.release
  y.release
  model.close
  lease.close
end
