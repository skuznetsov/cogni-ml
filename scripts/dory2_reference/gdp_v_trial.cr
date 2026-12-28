# Standalone research loader. The production runtime does not import this hook.
require "../../src/ml/models/dory2/metal/queued"
require "digest/sha256"
require "json"
require "set"

module Dory2Reference::GDPVTrial
  SCHEMA             = "dory2-gdp-v-q4k-ac"
  VERSION            = 1
  V_DIMS             = [3072_i64, 9216_i64]
  Q4_BLOCK_BYTES     =            144
  Q6_BLOCK_BYTES     =            210
  Q4_MATRIX_BYTES    = 15_925_248_i64
  Q6_MATRIX_BYTES    = 23_224_320_i64
  MAX_MANIFEST_BYTES = 1_i64 * 1024 * 1024
  HASH_BUFFER_BYTES  = 1024 * 1024

  struct Tensor
    getter physical_id : Int32
    getter name : String
    getter shape : Array(Int64)
    getter visit_count : Int32
    getter source_bytes : Int64
    getter source_sha256 : String
    getter payload_file : String
    getter payload_bytes : Int64
    getter payload_sha256 : String

    def initialize(@physical_id, @name, @shape, @visit_count, @source_bytes, @source_sha256,
                   @payload_file, @payload_bytes, @payload_sha256)
    end
  end

  class Manifest
    getter root : String
    getter visits : Array(Tuple(Int32, Int32))
    getter tensors : Array(Tensor)

    def initialize(dir : String)
      @root = self.class.directory!(dir)
      path = File.join(@root, "manifest.json")
      raise ArgumentError.new("GDP V manifest must not be a symlink") if File.symlink?(path)
      raise ArgumentError.new("GDP V manifest is missing or is not a regular file") unless File.file?(path)
      raise ArgumentError.new("GDP V manifest exceeds the size guard") if File.info(path).size > MAX_MANIFEST_BYTES

      document = JSON.parse(File.read(path))
      raise ArgumentError.new("Unexpected GDP V schema") unless document["schema"].as_s == SCHEMA
      raise ArgumentError.new("Unsupported GDP V version") unless document["version"].as_i64 == VERSION
      raise ArgumentError.new("GDP V requires two per-loop passes") unless document["loops"].as_i64 == 2 && document["cache_mode"].as_s == "per_loop"

      @visits = [] of Tuple(Int32, Int32)
      document["visits"].as_a.each do |item|
        pair = item.as_a
        raise ArgumentError.new("Invalid GDP V visit pair") unless pair.size == 2
        physical = self.class.int32!(pair[0], "visit physical id")
        logical = self.class.int32!(pair[1], "visit logical id")
        @visits << {physical, logical}
      end

      @tensors = [] of Tensor
      seen = Set(Int32).new
      document["tensors"].as_a.each do |item|
        physical = self.class.int32!(item["physical_id"], "physical id")
        raise ArgumentError.new("Duplicate GDP V physical id #{physical}") unless seen.add?(physical)
        name = item["name"].as_s
        raise ArgumentError.new("Invalid GDP V tensor name #{name.inspect}") unless name == "blk.#{physical}.attn_v.weight"
        shape = item["shape"].as_a.map(&.as_i64)
        raise ArgumentError.new("Invalid GDP V tensor shape for #{name}") unless shape == V_DIMS
        visit_count = self.class.int32!(item["visit_count"], "visit count")
        raise ArgumentError.new("Invalid GDP V visit count for #{name}") unless visit_count > 0

        source = item["source"]
        raise ArgumentError.new("Unexpected GDP V source type for #{name}") unless source["type"].as_s == "Q6_K"
        source_bytes = self.class.positive_i64!(source["nbytes"], "source bytes")
        source_sha256 = self.class.sha256!(source["sha256"], "source SHA-256")
        raise ArgumentError.new("Unexpected GDP V Q6_K byte count for #{name}") unless source_bytes == Q6_MATRIX_BYTES

        payload = item["payload"]
        raise ArgumentError.new("Unexpected GDP V payload type for #{name}") unless payload["type"].as_s == "Q4_K"
        payload_file = payload["file"].as_s
        raise ArgumentError.new("GDP V payload must be the selected layer's Q4 file") unless payload_file == "#{physical}.q4"
        payload_bytes = self.class.positive_i64!(payload["nbytes"], "payload bytes")
        payload_sha256 = self.class.sha256!(payload["sha256"], "payload SHA-256")
        raise ArgumentError.new("Unexpected GDP V Q4_K byte count for #{name}") unless payload_bytes == Q4_MATRIX_BYTES

        @tensors << Tensor.new(physical, name, shape, visit_count, source_bytes, source_sha256,
          payload_file, payload_bytes, payload_sha256)
      end
      raise ArgumentError.new("GDP V manifest selects no matrices") if @tensors.empty?
      raise ArgumentError.new("GDP V manifest has no selected visits") if @visits.empty?
    end

    # The layout list is deliberately a selected-only projection in logical order.
    def validate_layout!(layout : ML::Dory2::Layout) : Nil
      raise ArgumentError.new("GDP V layout mismatch") unless layout.loops == 2 && layout.cache_mode.per_loop?
      ids = @tensors.map(&.physical_id).to_set
      expected = layout.layers.select { |layer| layer.kind.gdp? && ids.includes?(layer.physical) }
      expected_visits = expected.map { |layer| {layer.physical, layer.logical} }
      raise ArgumentError.new("GDP V selected visits do not match the two-loop layout") unless @visits == expected_visits

      @tensors.each do |tensor|
        count = expected.count { |layer| layer.physical == tensor.physical_id }
        raise ArgumentError.new("GDP V visit count mismatch for #{tensor.name}") unless tensor.visit_count == count
        raise ArgumentError.new("GDP V selection is outside the GDP layout") if count == 0
      end
    end

    # Verify file identity and hashes before allocating Metal storage. The loader
    # repeats each hash after reading into its uncommitted buffer to close the race.
    def verify_payload_files! : Nil
      @tensors.each do |tensor|
        path = payload_path!(tensor)
        File.open(path, "rb") do |file|
          raise ArgumentError.new("Invalid GDP V payload file #{tensor.payload_file}") unless file.info.file? && file.size == tensor.payload_bytes
          digest = Digest::SHA256.new
          scratch = Bytes.new(HASH_BUFFER_BYTES)
          while (count = file.read(scratch)) > 0
            digest.update(scratch[0, count])
          end
          raise ArgumentError.new("GDP V payload digest mismatch for #{tensor.name}") unless digest.final.hexstring == tensor.payload_sha256
        end
      end
    end

    def payload_path!(tensor : Tensor) : String
      path = File.join(@root, tensor.payload_file)
      raise ArgumentError.new("GDP V payload must not be a symlink") if File.symlink?(path)
      raise ArgumentError.new("GDP V payload is missing or is not a regular file") unless File.file?(path)
      resolved = File.realpath(path)
      raise ArgumentError.new("GDP V payload escaped its directory") unless resolved == path && File.dirname(resolved) == @root
      path
    end

    def self.validate_q4_metadata!(raw : Bytes) : Nil
      raise ArgumentError.new("Incomplete GDP V Q4_K payload") unless raw.size % Q4_BLOCK_BYTES == 0
      (raw.size // Q4_BLOCK_BYTES).times do |block|
        offset = block * Q4_BLOCK_BYTES
        d = raw[offset].to_u16 | (raw[offset + 1].to_u16 << 8)
        dmin = raw[offset + 2].to_u16 | (raw[offset + 3].to_u16 << 8)
        raise ArgumentError.new("Nonfinite GDP V Q4_K metadata at block #{block}") if (d & 0x7c00_u16) == 0x7c00_u16 || (dmin & 0x7c00_u16) == 0x7c00_u16
      end
    end

    def self.validate_q6_metadata!(raw : Bytes) : Nil
      raise ArgumentError.new("Incomplete GDP V Q6_K source") unless raw.size % Q6_BLOCK_BYTES == 0
      (raw.size // Q6_BLOCK_BYTES).times do |block|
        offset = block * Q6_BLOCK_BYTES + Q6_BLOCK_BYTES - 2
        d = raw[offset].to_u16 | (raw[offset + 1].to_u16 << 8)
        raise ArgumentError.new("Nonfinite GDP V Q6_K source metadata at block #{block}") if (d & 0x7c00_u16) == 0x7c00_u16
      end
    end

    def self.verify_sha256!(raw : Bytes, expected : String, label : String) : Nil
      raise ArgumentError.new("#{label} digest mismatch") unless Digest::SHA256.hexdigest(raw) == expected
    end

    def self.directory!(dir : String) : String
      raise ArgumentError.new("GDP V trial directory does not exist") unless Dir.exists?(dir)
      File.realpath(dir)
    end

    def self.int32!(value : JSON::Any, label : String) : Int32
      integer = value.as_i64
      raise ArgumentError.new("Invalid GDP V #{label}") unless 0_i64 <= integer <= Int32::MAX.to_i64
      integer.to_i32
    end

    def self.positive_i64!(value : JSON::Any, label : String) : Int64
      integer = value.as_i64
      raise ArgumentError.new("Invalid GDP V #{label}") unless integer > 0
      integer
    end

    def self.sha256!(value : JSON::Any, label : String) : String
      digest = value.as_s
      raise ArgumentError.new("Invalid GDP V #{label}") unless /\A[0-9a-f]{64}\z/.matches?(digest)
      digest
    end
  end
end

module ML::Dory2::Metal
  class Weights
    @gdp_v_attempted = false

    # Replace selected physical Q6_K GDP V matrices before any session starts.
    # The authenticated replacement view is shared by every logical visit.
    def install_gdp_v_trial(dir : String) : Nil
      {% if flag?(:dory2_gdp_compact) %}
        raise ArgumentError.new("GDP V trial is incompatible with -Ddory2_gdp_compact")
      {% end %}
      raise "GDP V requires an open, unused quantized owner" if @base.null? || !@inspector.quantized? || @sessions != 0 || @gdp_v_attempted
      @gdp_v_attempted = true

      private_inspector = Inspector.new(@inspector.gguf.path)
      begin
        raise "GDP V owner source changed" unless private_inspector.quantized? &&
                                                  private_inspector.gguf.file_info.same_file?(@inspector.gguf.file_info) &&
                                                  private_inspector.gguf.file_info.size == @inspector.gguf.file_info.size

        manifest = Dory2Reference::GDPVTrial::Manifest.new(dir)
        layout = private_inspector.config.layout(2, CacheMode::PerLoop)
        manifest.validate_layout!(layout)

        staged = [] of {Dory2Reference::GDPVTrial::Tensor, GGUF::TensorInfo, GGUF::TensorInfo, Int64}
        payload_total = 0_i64
        bytes_saved = 0_i64
        visit_total = 0_i64
        manifest.tensors.each do |entry|
          source = private_inspector.tensor(entry.name)
          current = @inspector.tensor(entry.name)
          unless source.type.q6_k? && source.dims == Dory2Reference::GDPVTrial::V_DIMS &&
                 source.data_bytes == entry.source_bytes && source.offset == current.offset &&
                 current.type.q6_k? && current.dims == source.dims && current.data_bytes == source.data_bytes
            raise ArgumentError.new("Unexpected GDP V Q6_K source for #{entry.name}")
          end
          q4 = GGUF::TensorInfo.new(entry.name, source.dims, GGUF::TensorType::Q4_K, source.offset)
          unless entry.payload_bytes == q4.data_bytes && source.data_bytes > q4.data_bytes
            raise ArgumentError.new("Unexpected GDP V Q4_K byte count for #{entry.name}")
          end

          source_ptr = @base + private_inspector.gguf.data_offset + source.offset.to_i64
          source_view = @views[entry.name]
          unless source_view.size == source.data_bytes && source_view.buffer.contents.as(UInt8*) + source_view.offset == source_ptr
            raise ArgumentError.new("GDP V source view is no longer the mapped Q6_K tensor for #{entry.name}")
          end
          source_bytes = Bytes.new(source_ptr, source.data_bytes.to_i)
          Dory2Reference::GDPVTrial::Manifest.verify_sha256!(source_bytes, entry.source_sha256, "GDP V source #{entry.name}")
          Dory2Reference::GDPVTrial::Manifest.validate_q6_metadata!(source_bytes)

          raise ArgumentError.new("Conflicting compact GDP V cache for #{entry.name}") if @compact_gdp.has_key?(entry.name)
          manifest.payload_path!(entry)
          payload_total += entry.payload_bytes
          visit_total += entry.visit_count
          bytes_saved += (source.data_bytes - q4.data_bytes) * entry.visit_count
          staged << {entry, source, q4, payload_total - entry.payload_bytes}
        end

        manifest.verify_payload_files!
        device = ML::Metal::Device.instance
        available = Math.min(WeightPlatform.gs_max_buffer_length,
          device.recommended_working_set_size - device.current_allocated_size)
        raise IO::Error.new("Insufficient Metal working set for GDP V trial") if payload_total > available

        buffer = ML::MetalBuffer.new(payload_total)
        begin
          replacements = [] of {String, View, GGUF::TensorInfo}
          staged.each do |entry, _source, q4, offset|
            raw = Bytes.new(buffer.contents.as(UInt8*) + offset, entry.payload_bytes.to_i)
            File.open(manifest.payload_path!(entry), "rb") do |file|
              raise ArgumentError.new("GDP V payload changed during install for #{entry.name}") unless file.size == entry.payload_bytes
              file.read_fully(raw)
            end
            Dory2Reference::GDPVTrial::Manifest.verify_sha256!(raw, entry.payload_sha256, "GDP V payload #{entry.name}")
            Dory2Reference::GDPVTrial::Manifest.validate_q4_metadata!(raw)
            replacements << {entry.name, View.new(buffer, offset, entry.payload_bytes), q4}
          end

          old_views = replacements.map { |name, _, _| {name, @views[name]} }
          old_infos = replacements.map { |name, _, _| {name, @inspector.tensor(name)} }
          {% if flag?(:dory2_gdp_slim) || flag?(:dory2_gdp_plane) %}
            old_packed_v = replacements.map { |name, _, _| {name, @packed_gdp_v[name]?} }
          {% end %}
          @windows << buffer
          replacements.each do |name, view, info|
            @views[name] = view
            @inspector.tensors[name] = info
            {% if flag?(:dory2_gdp_slim) || flag?(:dory2_gdp_plane) %}
              @packed_gdp_v.delete(name)
            {% end %}
          end
        rescue ex
          old_views.try &.each { |name, view| @views[name] = view }
          old_infos.try &.each { |name, info| @inspector.tensors[name] = info }
          {% if flag?(:dory2_gdp_slim) || flag?(:dory2_gdp_plane) %}
            old_packed_v.try &.each do |name, cached|
              if cached
                @packed_gdp_v[name] = cached
              else
                @packed_gdp_v.delete(name)
              end
            end
          {% end %}
          if @windows.last? == buffer
            @windows.pop
          end
          buffer.release
          raise ex
        end

        ids = manifest.tensors.map(&.physical_id).join(",")
        STDERR.puts "GDP V trial matrices=#{ids} visits=#{visit_total} bytes_saved_per_step=#{bytes_saved}"
      ensure
        private_inspector.close
      end
    end
  end
end
