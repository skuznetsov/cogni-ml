require "spec"
require "../src/ml/models/qwen4/metal/session_snapshot"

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
end
