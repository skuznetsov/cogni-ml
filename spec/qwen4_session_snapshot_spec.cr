require "spec"
require "../src/ml/models/qwen4/metal/session_snapshot"
require "../src/ml/metal/process_lease"

private alias Snapshot = ML::GGUF::Qwen4::Metal::SessionSnapshot

private def with_snapshot_directory(&)
  directory = File.tempname("qwen4-session")
  Dir.mkdir(directory)
  begin
    yield directory
  ensure
    FileUtils.rm_rf(directory)
  end
end

describe Snapshot do
  it "opens journal segments separately and skips bounded historical state" do
    with_snapshot_directory do |directory|
      path = File.join(directory, "0000000000.q4sj")
      Snapshot.write(path, journal: true) do |stream|
        stream.write_int(0)
        stream.write_long(123_i64)
        stream.write_int(9)
      end
      expect_raises(ArgumentError, /magic/) { Snapshot.read(path, &.read_int) }
      Snapshot.read(path, journal: true) do |stream|
        stream.read_int.should eq(0)
        expect_raises(ArgumentError, /payload/) { stream.skip(13_i64) }
        stream.skip(8_i64)
        stream.read_int.should eq(9)
      end
      expect_raises(ArgumentError, /already exists/) do
        Snapshot.write(path, journal: true) { |stream| stream.write_int(1) }
      end
    end
  end

  it "publishes a complete snapshot and preserves it on repeated saves" do
    with_snapshot_directory do |directory|
      path = File.join(directory, "state.q4ss")
      Snapshot.write(path) { |stream| stream.write_int(2053) }
      Snapshot.read(path, &.read_int).should eq(2053)

      expect_raises(ArgumentError, /already exists/) do
        Snapshot.write(path) { |stream| stream.write_int(0) }
      end
      Snapshot.read(path, &.read_int).should eq(2053)
      Dir.children(directory).should eq(["state.q4ss"])
    end
  end

  it "clears the temporary file when serialization fails" do
    with_snapshot_directory do |directory|
      path = File.join(directory, "state.q4ss")
      expect_raises(IO::Error, /injected/) do
        Snapshot.write(path) do |stream|
          stream.write_int(2053)
          raise IO::Error.new("injected write error")
        end
      end
      Dir.children(directory).should be_empty
    end
  end

  it "rejects unsupported versions, truncated and extended payloads" do
    with_snapshot_directory do |directory|
      path = File.join(directory, "state.q4ss")
      Snapshot.write(path) { |stream| stream.write_int(2053) }
      original = File.read(path).to_slice
      changed = original.dup
      changed[4] ^= 0x01_u8
      File.write(path, changed)
      expect_raises(ArgumentError, /version/) { Snapshot.read(path, &.read_int) }

      File.write(path, original[0, original.size - 1])
      expect_raises(ArgumentError, /truncated/) { Snapshot.read(path, &.read_int) }

      File.write(path, original)
      File.open(path, "ab", &.write_byte(0_u8))
      expect_raises(ArgumentError, /unexpected payload length/) { Snapshot.read(path, &.read_int) }
    end
  end

  {% if flag?(:darwin) && flag?(:aarch64) %}
    it "drains pending restore blits before returning or rejecting a damaged payload" do
      lease = ML::Metal::ProcessLease.acquire
      begin
        unless ML::Metal::Device.init!
          pending!("Metal device is unavailable")
        end

        with_snapshot_directory do |directory|
          path = File.join(directory, "state.q4ss")
          chunk = Snapshot::STAGING_BYTES
          size = 2 * chunk + 4
          values = Bytes.new(size) { |index| ((index // chunk) + index).to_u8! }
          private_buffer = ML::MetalBuffer.new(size.to_i64, ML::StorageMode::Private)
          readback = ML::MetalBuffer.new(size.to_i64, ML::StorageMode::Shared)
          begin
            Snapshot.write(path) { |stream| stream.write_bytes(values) }
            Snapshot.read(path) { |stream| stream.transfer(private_buffer, 0_i64, size.to_i64) }
            ML::Metal::Dispatch.execute_blit do |blit|
              blit.copy_buffer(private_buffer, 0, readback, 0, size)
            end
            Bytes.new(readback.contents.as(UInt8*), size).should eq(values)

            File.open(path, "ab", &.write_byte(0_u8))
            expect_raises(ArgumentError, /unexpected payload length/) do
              Snapshot.read(path) { |stream| stream.transfer(private_buffer, 0_i64, size.to_i64) }
            end

            File.open(path, "r+") do |file|
              file.truncate(Snapshot::MAGIC.size + sizeof(Int32) + chunk + 4)
            end
            expect_raises(ArgumentError, /truncated/) do
              Snapshot.read(path) { |stream| stream.transfer(private_buffer, 0_i64, size.to_i64) }
            end
          ensure
            private_buffer.release
            readback.release
          end
        end
      ensure
        lease.close
      end
    end
  {% end %}
end
