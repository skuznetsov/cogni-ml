require "../../core/buffer"
require "../../metal/dispatch"

module ML::Dory2
  # Borrowed byte range. The owner keeps the storage alive through command completion.
  struct View
    getter buffer : ML::MetalBuffer
    getter offset : Int64
    getter size : Int64

    def initialize(@buffer, @offset, @size)
      unless @offset >= 0 && @size > 0 && @size <= @buffer.size - @offset
        raise ArgumentError.new("Dory2 view outside Metal buffer")
      end
    end

    def initialize(buffer : ML::MetalBuffer)
      initialize(buffer, 0_i64, buffer.size)
    end

    def slice(first : Int32, count : Int32) : self
      unless first >= 0 && count > 0 && count <= @size // 4 - first
        raise ArgumentError.new("Dory2 float slice outside view")
      end
      View.new(@buffer, @offset + first.to_i64 * 4, count.to_i64 * 4)
    end

    def bind(encoder : ML::Metal::ComputeEncoder, index : Int32,
             access : ML::Metal::BufferAccess = ML::Metal::BufferAccess::Read) : Nil
      encoder.set_buffer(@buffer, index, access, offset: @offset)
    end
  end
end
