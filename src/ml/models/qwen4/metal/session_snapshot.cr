require "file_utils"
require "../../../core/buffer"
require "../../../metal/dispatch"

module ML::GGUF::Qwen4::Metal
  # A small stream wrapper for exact Qwen4 greedy-session state.
  # The decoder owns the fixed tensor layout and writes those fields in a
  # deterministic order through this stream. Private Metal ranges are moved
  # through bounded Shared staging buffers without materializing the whole
  # KV cache in host memory.
  class SessionSnapshot
    MAGIC                 = "Q4SS".to_slice
    VERSION               = 2_i32
    JOURNAL_MAGIC         = "Q4SJ".to_slice
    JOURNAL_VERSION       = 1_i32
    STAGING_BYTES         = 16 * 1024 * 1024
    MAX_BLIT_OFFSET_BYTES = Int32::MAX.to_i64 + 1_i64

    @io : File
    @restoring : Bool
    @remaining_bytes : Int64
    @staging : ML::MetalBuffer?
    @finished : Bool
    @restore_staging = StaticArray(ML::MetalBuffer?, 2).new(nil)
    @restore_commands = StaticArray(ML::Metal::CommandBuffer?, 2).new(nil)
    @restore_slot = 0

    private def initialize(@io : File, @restoring : Bool, journal : Bool, file_size : Int64 = 0_i64)
      @remaining_bytes = file_size
      @staging = nil
      @finished = false

      expected_magic = journal ? JOURNAL_MAGIC : MAGIC
      version = journal ? JOURNAL_VERSION : VERSION
      if @restoring
        minimum_size = expected_magic.size.to_i64 + sizeof(Int32)
        if file_size < minimum_size
          raise ArgumentError.new("Qwen4 session snapshot is truncated")
        end

        magic = Bytes.new(expected_magic.size)
        read_bytes(magic)
        unless magic == expected_magic
          raise ArgumentError.new("Invalid Qwen4 session snapshot magic")
        end
        unless read_int == version
          raise ArgumentError.new("Unsupported Qwen4 session snapshot version")
        end
      else
        write_bytes(expected_magic)
        write_int(version)
      end
    end

    def self.write(path : String, *, journal : Bool = false, &block : SessionSnapshot -> Nil) : Nil
      directory = File.dirname(path)
      directory = "." if directory.empty?
      FileUtils.mkdir_p(directory)
      raise ArgumentError.new("Qwen4 session snapshot output already exists") if File.info?(path, false)

      temporary = File.tempfile("qwen4-session-", ".tmp", dir: directory)
      temporary_path = temporary.path
      stream = nil.as(SessionSnapshot?)
      begin
        stream = new(temporary, false, journal)
        yield stream.not_nil!
        temporary.flush
        sync_file!(temporary)
        temporary.close

        # A hard link publishes atomically and fails if the destination already
        # exists. Both names are in the same directory, so this cannot cross
        # filesystems and never replaces a user's earlier checkpoint.
        File.link(temporary_path, path)
      ensure
        stream.try(&.close)
        temporary.close unless temporary.closed?
        File.delete(temporary_path) if File.exists?(temporary_path)
      end
    end

    def self.read(path : String, *, journal : Bool = false, &block : SessionSnapshot -> T) : T forall T
      path_info = File.info?(path, false) || raise ArgumentError.new("Qwen4 session snapshot does not exist")
      unless path_info.file? && !path_info.symlink?
        raise ArgumentError.new("Qwen4 session snapshot must be a regular non-symlink file")
      end

      file = File.open(path, "rb")
      stream = nil.as(SessionSnapshot?)
      begin
        opened_info = file.info
        unless opened_info.same_file?(path_info) && opened_info.size == path_info.size
          raise ArgumentError.new("Qwen4 session snapshot changed while opening")
        end
        stream = new(file, true, journal, opened_info.size)
        result = yield stream.not_nil!
        stream.not_nil!.finish_read!
        result
      ensure
        stream.try(&.close)
        file.close unless file.closed?
      end
    end

    def restoring? : Bool
      @restoring
    end

    def write_int(value : Int32) : Nil
      ensure_mode!(restoring: false)
      bytes = uninitialized UInt8[4]
      IO::ByteFormat::LittleEndian.encode(value, bytes.to_slice)
      write_bytes(bytes.to_slice)
    end

    def read_int : Int32
      bytes = uninitialized UInt8[4]
      read_bytes(bytes.to_slice)
      IO::ByteFormat::LittleEndian.decode(Int32, bytes.to_slice)
    end

    def write_long(value : Int64) : Nil
      bytes = uninitialized UInt8[8]
      IO::ByteFormat::LittleEndian.encode(value, bytes.to_slice)
      write_bytes(bytes.to_slice)
    end

    def read_long : Int64
      bytes = uninitialized UInt8[8]
      read_bytes(bytes.to_slice)
      IO::ByteFormat::LittleEndian.decode(Int64, bytes.to_slice)
    end

    def write_bytes(bytes : Bytes) : Nil
      ensure_mode!(restoring: false)
      return if bytes.empty?
      @io.write(bytes)
    end

    def read_bytes(bytes : Bytes) : Nil
      ensure_mode!(restoring: true)
      return if bytes.empty?
      if bytes.size.to_i64 > @remaining_bytes
        raise ArgumentError.new("Qwen4 session snapshot payload is truncated or oversized")
      end
      begin
        @io.read_fully(bytes)
      rescue ex : IO::EOFError
        raise ArgumentError.new("Qwen4 session snapshot is truncated")
      end
      @remaining_bytes -= bytes.size
    end

    # Transfers exactly `length` bytes from a buffer to the writer or from the
    # reader into a buffer. All mutable decode-state buffers in Qwen4 are
    # Private; their ranges are staged in bounded chunks and each blit waits
    # for completion before the host reads or rewrites the Shared staging area.
    def transfer(buffer : ML::MetalBuffer, offset : Int64, length : Int64, *, restore_buffer : Bool = true) : Nil
      ensure_open!
      validate_range!(buffer, offset, length)
      return if length == 0

      if @restoring
        if restore_buffer
          transfer_into(buffer, offset, length)
        else
          skip(length)
        end
      else
        transfer_out(buffer, offset, length)
      end
    end

    def skip(length : Int64) : Nil
      ensure_mode!(restoring: true)
      unless length.in?(0_i64..@remaining_bytes)
        raise ArgumentError.new("Qwen4 session snapshot payload is truncated or oversized")
      end
      @io.seek(length, IO::Seek::Current)
      @remaining_bytes -= length
    end

    def close : Nil
      @restore_staging.each_with_index do |buffer, slot|
        begin
          finish_restore_slot(slot)
        rescue
          # An incomplete restore has already discarded its decoder state.
        ensure
          buffer.try(&.release)
          @restore_staging[slot] = nil
        end
      end
      if staging = @staging
        staging.release
        @staging = nil
      end
      @finished = true
    end

    protected def finish_read! : Nil
      ensure_mode!(restoring: true)
      unless @remaining_bytes == 0 && @io.read_byte.nil?
        raise ArgumentError.new("Qwen4 session snapshot has an unexpected payload length")
      end
      2.times { |slot| finish_restore_slot(slot) }
      @finished = true
    end

    private def transfer_out(buffer : ML::MetalBuffer, offset : Int64, length : Int64) : Nil
      cursor = 0_i64
      if buffer.storage_mode == ML::StorageMode::Shared
        contents = buffer.contents
        raise IO::Error.new("Qwen4 Shared buffer has no CPU contents") if contents.null?
        source = contents.as(UInt8*) + offset
        while cursor < length
          count = transfer_chunk(length - cursor)
          bytes = Bytes.new(source + cursor, count)
          write_bytes(bytes)
          cursor += count
        end
        return
      end

      validate_blit_range!(offset, length)
      staging = staging_buffer
      destination = staging.contents
      raise IO::Error.new("Qwen4 snapshot staging buffer has no CPU contents") if destination.null?
      while cursor < length
        count = transfer_chunk(length - cursor)
        ML::Metal::Dispatch.execute_blit do |blit|
          blit.copy_buffer(buffer, (offset + cursor).to_i32, staging, 0, count)
        end
        bytes = Bytes.new(destination.as(UInt8*), count)
        write_bytes(bytes)
        cursor += count
      end
    end

    private def transfer_into(buffer : ML::MetalBuffer, offset : Int64, length : Int64) : Nil
      cursor = 0_i64
      if buffer.storage_mode == ML::StorageMode::Shared
        contents = buffer.contents
        raise IO::Error.new("Qwen4 Shared buffer has no CPU contents") if contents.null?
        destination = contents.as(UInt8*) + offset
        while cursor < length
          count = transfer_chunk(length - cursor)
          read_bytes(Bytes.new(destination + cursor, count))
          cursor += count
        end
        return
      end

      validate_blit_range!(offset, length)
      # Refill one slot while the previous blit consumes the other.
      while cursor < length
        slot = @restore_slot
        finish_restore_slot(slot)
        staging = @restore_staging[slot] ||= ML::MetalBuffer.new(STAGING_BYTES.to_i64, ML::StorageMode::Shared)
        source = staging.contents
        raise IO::Error.new("Qwen4 snapshot staging buffer has no CPU contents") if source.null?
        count = transfer_chunk(length - cursor)
        read_bytes(Bytes.new(source.as(UInt8*), count))
        @restore_commands[slot] = ML::Metal::Dispatch.execute_blit_async do |blit|
          blit.copy_buffer(staging, 0, buffer, (offset + cursor).to_i32, count)
        end
        @restore_slot = 1 - slot
        cursor += count
      end
    end

    private def finish_restore_slot(slot : Int32) : Nil
      return unless command = @restore_commands[slot]
      @restore_commands[slot] = nil
      command.wait
    end

    private def staging_buffer : ML::MetalBuffer
      @staging ||= ML::MetalBuffer.new(STAGING_BYTES.to_i64, ML::StorageMode::Shared)
    end

    private def transfer_chunk(remaining : Int64) : Int32
      Math.min(remaining, STAGING_BYTES.to_i64).to_i32
    end

    private def validate_range!(buffer : ML::MetalBuffer, offset : Int64, length : Int64) : Nil
      ensure_open!
      unless offset >= 0 && length >= 0 && offset <= buffer.size && length <= buffer.size - offset
        raise ArgumentError.new("Qwen4 session snapshot buffer range is out of bounds")
      end
    end

    private def validate_blit_range!(offset : Int64, length : Int64) : Nil
      if offset < 0 || offset > Int32::MAX || length > MAX_BLIT_OFFSET_BYTES - offset
        raise ArgumentError.new("Qwen4 session snapshot range exceeds the Metal blit offset limit")
      end
    end

    private def ensure_mode!(restoring : Bool) : Nil
      ensure_open!
      unless @restoring == restoring
        operation = restoring ? "read" : "write"
        raise IO::Error.new("Cannot #{operation} through a Qwen4 session snapshot in the wrong mode")
      end
    end

    private def ensure_open! : Nil
      raise IO::Error.new("Qwen4 session snapshot stream is already closed") if @finished
    end

    private def self.sync_file!(file : File) : Nil
      if LibC.fsync(file.fd.to_i) != 0
        raise IO::Error.from_errno("Could not sync Qwen4 session snapshot")
      end
    end
  end
end
