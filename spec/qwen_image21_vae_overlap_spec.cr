require "spec"
require "../src/ml/models/qwen_image21/metal/vae_decode"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  private alias OverlapVae = ML::QwenImage21::Metal::VaeDecode::DecoderPreload

  private def with_overlap_checkpoint(truncated = false, &)
    root = File.tempname("qwen-vae-overlap", "")
    vae = File.join(root, "vae")
    Dir.mkdir_p(vae)
    path = File.join(vae, "diffusion_pytorch_model.safetensors")
    # Deliberately shuffled, with an encoder gap and a tensor larger than the read buffer.
    count = 262145
    header = {
      "post_quant_conv.bias"                         => {"dtype" => "F32", "shape" => [1], "data_offsets" => [4 * count + 12, 4 * count + 16]},
      "decoder.test.bias"                            => {"dtype" => "F32", "shape" => [1], "data_offsets" => [4 * count, 4 * count + 4]},
      "encoder.test.weight"                          => {"dtype" => "F32", "shape" => [1], "data_offsets" => [4 * count + 4, 4 * count + 8]},
      "decoder.up_blocks.0.upsampler.time_conv.bias" => {"dtype" => "F32", "shape" => [1], "data_offsets" => [4 * count + 8, 4 * count + 12]},
      "decoder.test.weight"                          => {"dtype" => "F32", "shape" => [count], "data_offsets" => [0, 4 * count]},
    }.to_json
    File.open(path, "wb") do |io|
      io.write_bytes(header.bytesize.to_u64, IO::ByteFormat::LittleEndian)
      io << header
      io.write(Bytes.new(4 * count + (truncated ? 12 : 16)))
    end
    begin
      yield root
    ensure
      File.delete(path)
      Dir.delete(vae)
      Dir.delete(root)
    end
  end

  describe "Qwen Image decoder overlap" do
    it "reclaims cached decoder scratch only for a warm M2 Max square" do
      vae = ML::QwenImage21::Metal::VaeDecode
      vae.reclaim_cached_scratch?(true, "Apple M2 Max", 64, 64, "1").should be_true
      vae.reclaim_cached_scratch?(false, "Apple M2 Max", 64, 64, "1").should be_false
      vae.reclaim_cached_scratch?(true, "Apple M2 Max", 64, 64, nil).should be_true
      vae.reclaim_cached_scratch?(true, "Apple M2 Max", 64, 64, "unknown").should be_false
      vae.reclaim_cached_scratch?(false, "Apple M2 Max", 64, 64, nil).should be_false
      vae.reclaim_cached_scratch?(true, "Apple M2", 64, 64, nil).should be_false
      vae.reclaim_cached_scratch?(true, "Apple M2 Max", 64, 32, nil).should be_false
      vae.reclaim_cached_scratch?(true, "Apple M2 Max", 64, 64, "0").should be_false
      vae.reclaim_cached_scratch?(true, "Apple M2 Max", 32, 32, "1").should be_false
      vae.reclaim_cached_scratch?(true, "Apple M2 Max", 64, 32, "1").should be_false
      vae.reclaim_cached_scratch?(true, "Apple M2", 64, 64, "1").should be_false
    end

    it "only opts in for a cold 1024-square request on M2 Max" do
      OverlapVae.enabled?(false, "Apple M2 Max", 64, 64, "1").should be_true
      OverlapVae.enabled?(true, "Apple M2 Max", 64, 64, "1").should be_false
      OverlapVae.enabled?(false, "Apple M2 Max", 64, 64, nil).should be_false
      OverlapVae.enabled?(false, "Apple M2 Max", 64, 64, "0").should be_false
      OverlapVae.enabled?(false, "Apple M2 Max", 32, 128, "1").should be_false
      OverlapVae.enabled?(false, "Apple M2", 64, 64, "1").should be_false
    end

    it "reads decoder and post-quant extents exactly once, skipping the encoder and temporal upsampling" do
      with_overlap_checkpoint do |root|
        task = OverlapVae.new(root)
        begin
          task.start
          expect_raises(Exception, /already started/) { task.start }
          task.finish(Time.instant).should eq(4 * 262145 + 8)
        ensure
          task.close
        end
      end
    end

    it "rejects truncated extents without replacing the normal decoder error path" do
      with_overlap_checkpoint(truncated: true) do |root|
        task = OverlapVae.new(root)
        task.start
        task.finish(Time.instant).should be_nil
        task.close
        task.close
      end
    end

    it "drains a discarded preload on early exit" do
      with_overlap_checkpoint do |root|
        task = OverlapVae.new(root)
        task.start
        task.close
        task.close
      end
    end
  end
{% end %}
