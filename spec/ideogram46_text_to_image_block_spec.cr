require "spec"
require "../src/ml/models/ideogram46/metal/text_to_image_block"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  private def upload_block_input(path : String, size : Int32) : ML::MetalBuffer
    value = File.read(path).to_slice
    raise ArgumentError.new("Unexpected Ideogram block fixture size for #{path}") unless value.size == size
    buffer = ML::MetalBuffer.new(size.to_i64)
    buffer.write_bytes(value.to_unsafe, value.size)
    buffer
  end

  private alias IdeogramBlock = ML::Ideogram46::Metal::TextToImageBlock

  private def run_ideogram_block(block : IdeogramBlock, inputs : Array(ML::MetalBuffer),
                                 output : ML::MetalBuffer, work : IdeogramBlock::Workspace,
                                 *, tiled : Bool, read : Bool = true) : Array(Float32)
    command = ML::Metal::CommandBuffer.new
    encoder = ML::Metal::ComputeEncoder.new(command)
    block.encode(encoder, inputs[0], inputs[1], inputs[2], output, work, tiled_attention: tiled)
    encoder.end_encoding
    command.commit
    command.wait
    read ? output.read(work.tokens * IdeogramBlock::HIDDEN) : [] of Float32
  end

  describe IdeogramBlock do
    if (model = ENV["IDEOGRAM46_BLOCK_MODEL"]?) && (probe = ENV["IDEOGRAM46_BLOCK_PROBE"]?)
      it "matches the official quantized block within BF16 error bounds" do
        manifest = JSON.parse(File.read(File.join(probe, "manifest.json")))
        packed_format = manifest["format"].as_s
        tokens = manifest["tokens"].as_i
        values = tokens * IdeogramBlock::HIDDEN
        bytes = values * sizeof(Float32)
        ML::Metal::Device.init!
        block = IdeogramBlock.load(model, manifest["layer"].as_i)
        work = nil
        buffers = [] of ML::MetalBuffer
        begin
          work = IdeogramBlock::Workspace.new(tokens)
          { {"input.f32", bytes}, {"adaln.f32", IdeogramBlock::ADALN_DIM * sizeof(Float32)},
           {"positions.i32", tokens * 3 * sizeof(Int32)} }.each do |name, size|
            buffers << upload_block_input(File.join(probe, name), size)
          end
          output = ML::MetalBuffer.new(bytes.to_i64)
          buffers << output
          control = run_ideogram_block(block, buffers, output, work, tiled: false)
          tiled = run_ideogram_block(block, buffers, output, work, tiled: true)
          if ENV["IDEOGRAM46_BENCHMARK_BLOCK"]? == "1"
            plain_times = [] of Float64
            tiled_times = [] of Float64
            3.times do |pair|
              order = pair.odd? ? {true, false} : {false, true}
              order.each do |use_tiled|
                started = Time.instant
                run_ideogram_block(block, buffers, output, work, tiled: use_tiled, read: false)
                (use_tiled ? tiled_times : plain_times) << (Time.instant - started).total_milliseconds
              end
            end
            puts "Ideogram block latency, ms: control=#{plain_times}, tiled=#{tiled_times}"
          end
          reference_data = File.read(File.join(probe, "output.f32"))
          reference_data.bytesize.should eq(bytes)
          expected = reference_data.to_unsafe.as(Float32*)
          {control, tiled}.each_with_index do |actual, mode|
            max_abs = 0.0_f32
            squared_error = 0.0
            squared_signal = 0.0
            values.times do |i|
              actual[i].finite?.should be_true
              ref = expected[i]
              delta = (actual[i] - ref).abs
              max_abs = {max_abs, delta}.max
              squared_error += delta.to_f64 ** 2
              squared_signal += ref.to_f64 ** 2
            end
            relative_rms = Math.sqrt(squared_error / squared_signal)
            puts "Ideogram #{packed_format} block: tokens=#{tokens} tiled=#{mode == 1} max_abs=#{max_abs} relative_rms=#{relative_rms}"
            relative_rms.should be < 0.001
            max_abs.should be < 0.03
          end
        ensure
          buffers.each(&.release)
          work.try(&.release)
          block.release
        end
      end
    end
  end
{% end %}
