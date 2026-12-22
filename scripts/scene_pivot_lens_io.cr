# Streaming raw token-major Float32 diagnostic inputs and outputs.
module ScenePivotLensIO
  extend self

  CHUNK_ROWS = 1024

  def run(input : String, output : String, input_dim : Int32, output_dim : Int32, & : Array(Float32) -> Array(Float32)) : Nil
    raise "little-endian host required" unless IO::ByteFormat::SystemEndian == IO::ByteFormat::LittleEndian
    size = File.size(input)
    stride = input_dim.to_i64 * sizeof(Float32)
    raise "input must contain complete nonempty hidden rows" unless size > 0 && size % stride == 0
    if File.exists?(output)
      raise "input and output must differ" if File.realpath(input) == File.realpath(output)
      raise "output already exists"
    end
    File.open(input, "rb") do |source|
      File.open(output, "wb") do |sink|
        remaining = size // stride
        while remaining > 0
          rows = Math.min(remaining, CHUNK_ROWS.to_i64).to_i32
          hidden = Array(Float32).new(rows * input_dim, 0_f32)
          source.read_fully(Bytes.new(hidden.to_unsafe.as(UInt8*), hidden.size * sizeof(Float32)))
          raise "nonfinite hidden row" unless hidden.all?(&.finite?)
          velocity = yield hidden
          raise "invalid velocity" unless velocity.size == rows * output_dim && velocity.all?(&.finite?)
          sink.write(Bytes.new(velocity.to_unsafe.as(UInt8*), velocity.size * sizeof(Float32)))
          remaining -= rows
        end
      end
    end
  end
end
