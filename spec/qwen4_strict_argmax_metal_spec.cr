require "spec"
require "../src/ml/models/qwen4/metal/decoder"
require "../src/ml/metal/process_lease"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  private alias StrictArgmax = ML::GGUF::Qwen4::Metal::StrictArgmax
  private alias ArgmaxView = ML::GGUF::Qwen4::Metal::ExpertProjection::View
  private alias GreedyDecoder = ML::GGUF::Qwen4::Metal::Decoder

  private def gpu_argmax(logits : Array(Float32), reduction : StrictArgmax) : Int32
    buffer = ML::MetalBuffer.from_array(logits)
    begin
      view = ArgmaxView.new(buffer, 0_i64, logits.size.to_i64 * sizeof(Float32))
      ML::Metal::Dispatch.execute_sequence do |command|
        encoder = ML::Metal::ComputeEncoder.new(command)
        begin
          reduction.encode(encoder, view)
        ensure
          encoder.end_encoding
        end
      end
      reduction.read
    ensure
      buffer.release
    end
  end

  describe StrictArgmax do
    it "matches CPU tie breaking, handles partial tiles, and rejects non-finite logits" do
      lease = ML::Metal::ProcessLease.acquire
      begin
        pending!("Metal device is unavailable") unless ML::Metal::Device.init!
        # Exercise a partial tile and multiple tiles per final reduction lane.
        logits = Array(Float32).new(248_319, -8.0_f32)
        reduction = StrictArgmax.new(logits.size)
        begin
          logits[255] = 0.0_f32
          logits[256] = -0.0_f32
          logits[-1] = 0.0_f32
          gpu_argmax(logits, reduction).should eq(GreedyDecoder.greedy(logits))
          gpu_argmax(logits, reduction).should eq(255)

          logits[-1] = 9.0_f32
          gpu_argmax(logits, reduction).should eq(logits.size - 1)
          [Float32::NAN, Float32::INFINITY, -Float32::INFINITY].each do |invalid|
            logits[-2] = invalid
            expect_raises(IO::Error, /non-finite logit/) { gpu_argmax(logits, reduction) }
          end
          logits[-2] = -8.0_f32
          gpu_argmax(logits, reduction).should eq(logits.size - 1)
        ensure
          reduction.close
        end
      ensure
        lease.close
      end
    end
  end
{% end %}
