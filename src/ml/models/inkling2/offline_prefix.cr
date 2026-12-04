require "digest/sha256"
require "json"
require "./metal/offline_prefix_state"

module ML::GGUF
  # The file contains only committed state at the sealed prefix. Each restore
  # allocates its own space for the suffix and generated rows.
  class Inkling2OfflinePrefix
    private FORMAT             = "inkling2-qbit-p4-gqa3-arm64-le-v1"
    private PART_COUNT         = 290
    private MAX_MANIFEST_BYTES = 64 * 1024
    private DIGEST_CHUNK_BYTES = 8 * 1024 * 1024

    private record Part, name : String, bytes : Int64, sha256 : String do
      include JSON::Serializable
    end

    private record Manifest, format : String, gguf_sha256 : String, rows : Int32,
      context : Int32, prefill_tile : Int32, parts : Array(Part) do
      include JSON::Serializable
    end

    getter rows : Int32
    getter? retain : Bool
    getter suffix_lookback : Int32?
    getter? batch_suffix : Bool

    @manifest : Manifest
    @prefix : Array(Int32)
    @payload_path : String
    @vocab_size : Int32

    def initialize(path : String, gguf : GGUFFile, context : Int32, tile : Int32, @vocab_size : Int32,
                   *, @retain : Bool = false, @suffix_lookback : Int32? = nil, @batch_suffix : Bool = false)
      if (lookback = @suffix_lookback) && (!@retain || lookback <= 0)
        raise ArgumentError.new("Inkling 2 suffix lookback requires retention and a positive token count")
      end
      if @batch_suffix && !@retain
        raise ArgumentError.new("Inkling 2 batched suffix prefill requires retention")
      end
      @payload_path = File.join(path, "state.bin")
      @manifest = File.open(File.join(path, "manifest.json"), "rb") do |file|
        size = file.size
        unless size.in?(1_i64..MAX_MANIFEST_BYTES)
          raise ArgumentError.new("Inkling 2 snapshot manifest size is invalid")
        end
        contents = Bytes.new(size.to_i32)
        file.read_fully(contents)
        raise ArgumentError.new("Inkling 2 snapshot manifest exceeds its size limit") unless file.read_byte.nil?
        Manifest.from_json(String.new(contents))
      end
      @rows = @manifest.rows
      unless @manifest.format == FORMAT && @manifest.context == context && @manifest.prefill_tile == tile &&
             @rows > Inkling2ColdP4Cache::HOT_ROWS && @rows < context
        raise ArgumentError.new("Inkling 2 snapshot format or execution profile mismatch")
      end
      unless @manifest.parts.size == PART_COUNT && @manifest.parts.all? { |part| part.bytes.in?(1_i64..Int32::MAX) } &&
             File.size(@payload_path) == @manifest.parts.sum(0_i64, &.bytes)
        raise ArgumentError.new("Inkling 2 snapshot payload length or component count mismatch")
      end
      @prefix = Array(Int32).new(@rows, 0)
      File.open(@payload_path, "rb") do |file|
        read_part(file, 0, "tokens.i32le", self.class.byte_view(@prefix))
      end
      unless @prefix.all? { |id| id.in?(0...@vocab_size) }
        raise ArgumentError.new("Inkling 2 snapshot token ID is outside the model vocabulary")
      end
      unless @manifest.gguf_sha256 == self.class.model_digest(gguf)
        raise ArgumentError.new("Inkling 2 snapshot GGUF fingerprint mismatch")
      end
    end

    def matches?(tokens : Array(Int32)) : Bool
      return false if tokens.size < @rows

      @prefix.each_with_index { |id, i| return false if id != tokens[i] }
      true
    end

    def restore(resident : Inkling2Resident, limit : Int32, *, progressive_p4 : Bool = false) : Array(Float32)
      logits = Array(Float32).new(@vocab_size, 0_f32)
      File.open(@payload_path, "rb") do |file|
        read_part(file, 0, "tokens.i32le", Bytes.new(@rows * sizeof(Int32)))
        read_part(file, 1, "logits.f32le", self.class.byte_view(logits))
        resident.with_offline_prefix_buffers(@rows, restore_limit: limit, progressive_p4: progressive_p4) do |buffers|
          unless buffers.size + 2 == PART_COUNT
            raise ArgumentError.new("Inkling 2 snapshot resident layout mismatch")
          end
          buffers.each_with_index { |(name, bytes), index| read_part(file, index + 2, name, bytes) }
          raise ArgumentError.new("Inkling 2 snapshot contains trailing data") unless file.read_byte.nil?
        end
      end
      logits
    end

    def self.save(path : String, gguf : GGUFFile, context : Int32, resident : Inkling2Resident,
                  tokens : Array(Int32), logits : Array(Float32)) : Nil
      fingerprint = model_digest(gguf)
      Dir.mkdir(path, 0o700)
      parts = [] of Part
      resident.with_offline_prefix_buffers(tokens.size) do |buffers|
        unless buffers.size + 2 == PART_COUNT
          raise ArgumentError.new("Inkling 2 snapshot resident layout mismatch")
        end
        File.open(File.join(path, "state.bin"), "wb", perm: 0o600) do |file|
          parts << write_part(file, "tokens.i32le", byte_view(tokens))
          parts << write_part(file, "logits.f32le", byte_view(logits))
          buffers.each { |name, bytes| parts << write_part(file, name, bytes) }
          file.flush
          file.fsync
        end
      end

      manifest = Manifest.new(FORMAT, fingerprint, tokens.size, context, resident.offline_prefix_tile, parts)
      pending = File.join(path, "manifest.pending")
      File.open(pending, "w", perm: 0o600) do |file|
        manifest.to_json(file)
        file.flush
        file.fsync
      end
      File.rename(pending, File.join(path, "manifest.json"))
    end

    private def read_part(file : File, index : Int32, name : String, bytes : Bytes) : Nil
      part = @manifest.parts[index]
      unless part.name == name && part.bytes == bytes.size
        raise ArgumentError.new("Inkling 2 snapshot component shape mismatch for #{name}")
      end
      file.read_fully(bytes)
      unless Digest::SHA256.hexdigest(bytes) == part.sha256
        raise ArgumentError.new("Inkling 2 snapshot checksum mismatch for #{name}")
      end
    end

    private def self.write_part(file : File, name : String, bytes : Bytes) : Part
      file.write(bytes)
      Part.new(name, bytes.size.to_i64, Digest::SHA256.hexdigest(bytes))
    end

    protected def self.byte_view(values : Array(T)) : Bytes forall T
      Bytes.new(values.to_unsafe.as(UInt8*), values.size * sizeof(T))
    end

    protected def self.model_digest(gguf : GGUFFile) : String
      gguf.with_mapped_file_reader do |reader, size|
        buffer = Bytes.new(DIGEST_CHUNK_BYTES)
        Digest::SHA256.hexdigest do |digest|
          remaining = size
          while remaining > 0
            count = Math.min(buffer.size, remaining).to_i32
            chunk = buffer[0, count]
            reader.read_fully(chunk)
            digest.update(chunk)
            remaining -= count
          end
        end
      end
    end
  end
end
