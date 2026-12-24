# Run this standalone with -Dscene_pivot_trace -Dscene_throw_tap_spec.
{% if flag?(:scene_throw_tap_spec) %}
  require "spec"
  require "json"
  require "file_utils"
  require "../scripts/scene_pivot_tap"

  # A synchronous CPU stand-in for the two row-copy kernels. It exercises the
  # session's offsets, ordering and I/O without requiring a Metal device.
  module ML
    class MetalBuffer
      getter size : Int64
      @data : Bytes

      def initialize(@size : Int64)
        @data = Bytes.new(@size.to_i, 0_u8)
      end

      def contents : Pointer(Void)
        @data.to_unsafe.as(Void*)
      end

      def write_bytes(ptr : Pointer(UInt8), size : Int) : Nil
        ptr.copy_to(@data.to_unsafe, size)
      end

      def release : Nil
      end
    end

    module Metal
      enum BufferAccess
        Read
        Write
      end

      module PipelineCache
        def self.get_or_compile(name : String, source : String) : String
          name
        end
      end

      class ComputeEncoder
        @buffers = {} of Int32 => {MetalBuffer, Int64}
        @values = {} of Int32 => UInt32
        @pipeline = ""

        def set_pipeline(pipeline : String) : self
          @pipeline = pipeline
          self
        end

        def set_buffer(buffer : MetalBuffer, index : Int32, access : BufferAccess = BufferAccess::Read,
                       offset : Int64 = 0) : self
          @buffers[index] = {buffer, offset}
          self
        end

        def set_value(value : UInt32, index : Int32) : self
          @values[index] = value
          self
        end

        def dispatch_1d(count : Int32, group : Int32) : Nil
          src, src_offset = @buffers[0]
          dst, dst_offset = @buffers[1]
          indices, _ = @buffers[2]
          input = (src.contents.as(UInt8*) + src_offset).as(Float32*)
          output = (dst.contents.as(UInt8*) + dst_offset).as(Float32*)
          rows = indices.contents.as(UInt32*)
          dim = @values[3].to_i
          raise "unexpected count" unless @values[4] == count
          count.times do |i|
            index = rows[i // dim].to_i * dim + i % dim
            if @pipeline == "scene_patch"
              output[index] = input[i]
            else
              output[i] = input[index]
            end
          end
        end
      end
    end
  end

  private def float_bytes(values : Array(Float32)) : Bytes
    Bytes.new(values.to_unsafe.as(UInt8*), values.size * 4)
  end

  private def read_floats(path : String) : Array(Float32)
    size = File.size(path)
    values = Array(Float32).new((size // 4).to_i, 0_f32)
    File.open(path, "rb") { |f| f.read_fully(float_bytes(values)) }
    values
  end

  private def fixture_buffer : ML::MetalBuffer
    buf = ML::MetalBuffer.new(1027_i64 * 2 * 4)
    data = buf.contents.as(Float32*)
    (1027 * 2).times { |i| data[i] = i.to_f32 }
    buf
  end

  describe "scene throw branch tap" do
    it "captures injected pre-residual branches in order for sparse rows and a nonzero target offset" do
      dir = File.join(Dir.tempdir, "scene-throw-tap-#{Process.pid}-#{Random.rand(1_000_000_000)}")
      Dir.mkdir(dir)
      begin
        trace = File.join(dir, "trace")
        donor = File.join(dir, "donor")
        File.write(donor, float_bytes([91_f32, 92_f32, 93_f32, 94_f32]))
        job = JSON.parse({trace: trace, patch: donor, rows: [1, 5], layer: 1, branch: "ffn", branches_only: true}.to_json)
        encoder = ML::Metal::ComputeEncoder.new
        buf = fixture_buffer
        ScenePivotTap.run(job, 2, 2) do
          tap = ScenePivotTap.active.not_nil!
          tap.capture(encoder, buf, 3, 0, 2)
          2.times do |layer|
            {"attn", "ffn"}.each_with_index do |name, branch|
              tap.branch(encoder, buf, 3, layer, name, 2)
              tap.capture(encoder, buf, 3, 1 + 4 * layer + 2 * branch, 2)
              tap.capture(encoder, buf, 3, 2 + 4 * layer + 2 * branch, 2)
            end
          end
        end
        original = [8_f32, 9_f32, 16_f32, 17_f32]
        read_floats(trace).should eq(original * 3 + [91_f32, 92_f32, 93_f32, 94_f32])
        buf.contents.as(Float32*)[8].should eq(91_f32)
        buf.contents.as(Float32*)[10].should eq(10_f32)
      ensure
        FileUtils.rm_rf(dir)
      end
    end

    it "replays each branch stream slot and requires every hook in order" do
      dir = File.join(Dir.tempdir, "scene-throw-stream-#{Process.pid}-#{Random.rand(1_000_000_000)}")
      Dir.mkdir(dir)
      begin
        stream = File.join(dir, "stream")
        trace = File.join(dir, "trace")
        values = Array(Float32).new(16) { |i| (100 + i).to_f32 }
        File.write(stream, float_bytes(values))
        job = JSON.parse({trace: trace, branch_stream: stream, rows: [1, 5], branches_only: true}.to_json)
        encoder = ML::Metal::ComputeEncoder.new
        buf = fixture_buffer
        ScenePivotTap.run(job, 2, 2) do
          tap = ScenePivotTap.active.not_nil!
          2.times do |layer|
            {"attn", "ffn"}.each_with_index do |name, branch|
              tap.branch(encoder, buf, 3, layer, name, 2)
              tap.capture(encoder, buf, 3, 1 + 4 * layer + 2 * branch, 2)
            end
          end
        end
        read_floats(trace).should eq(values)
        buf.contents.as(Float32*)[10].should eq(10_f32)
        expect_raises(Exception, "unexpected stream order") do
          ScenePivotTap.run(job, 2, 2) do
            ScenePivotTap.active.not_nil!.branch(encoder, buf, 3, 0, "ffn", 2)
          end
        end
        expect_raises(Exception, "stream hooks not reached") do
          stream_only = JSON.parse({branch_stream: stream, rows: [1, 5]}.to_json)
          ScenePivotTap.run(stream_only, 2, 2) { }
        end
      ensure
        FileUtils.rm_rf(dir)
      end
    end

    it "rejects ambiguous modes and invalid inputs" do
      [
        {trace: "/tmp/trace", rows: [0], qk_only: true, branches_only: true},
        {rows: [0], branches_only: true},
        {rows: [0], patch: "/tmp/patch", branch_stream: "/tmp/stream"},
        {trace: "/tmp/trace", rows: [1, 1]},
        {trace: "/tmp/trace", rows: [0], branch_stream: "relative"},
        {trace: "/tmp/trace", rows: [0], layer: 0, branch: "attn"},
      ].each do |job|
        expect_raises(Exception) { ScenePivotTap::Session.new(JSON.parse(job.to_json), 2, 2) }
      end
    end

    it "preserves full and Q/K trace layouts" do
      dir = File.join(Dir.tempdir, "scene-throw-legacy-#{Process.pid}-#{Random.rand(1_000_000_000)}")
      Dir.mkdir(dir)
      begin
        trace = File.join(dir, "trace")
        encoder = ML::Metal::ComputeEncoder.new
        buf = fixture_buffer
        original = [8_f32, 9_f32, 16_f32, 17_f32]
        full = JSON.parse({trace: trace, rows: [1, 5]}.to_json)
        ScenePivotTap.run(full, 2, 2) do
          tap = ScenePivotTap.active.not_nil!
          9.times { |slot| tap.capture(encoder, buf, 3, slot, 2) }
        end
        read_floats(trace).should eq(original * 9)
        qk = JSON.parse({trace: trace, rows: [1, 5], qk_only: true}.to_json)
        ScenePivotTap.run(qk, 2, 2) do
          tap = ScenePivotTap.active.not_nil!
          2.times do |layer|
            tap.qk(encoder, buf, buf, 3, layer, 2)
            tap.capture(encoder, buf, 3, 1 + 4 * layer, 2)
          end
        end
        read_floats(trace).should eq(original * 4)
      ensure
        FileUtils.rm_rf(dir)
      end
    end

    it "rejects truncated and nonfinite stream data before replay" do
      file = File.tempfile("scene-throw-invalid")
      begin
        job = JSON.parse({branch_stream: file.path, rows: [1, 5]}.to_json)
        expect_raises(Exception, "invalid branch stream size") do
          ScenePivotTap::Session.new(job, 2, 2)
        end
        File.write(file.path, float_bytes(Array(Float32).new(16, Float32::NAN)))
        expect_raises(Exception, "nonfinite branch stream") do
          ScenePivotTap::Session.new(job, 2, 2)
        end
      ensure
        file.close
        File.delete(file.path)
      end
    end
  end
{% end %}
