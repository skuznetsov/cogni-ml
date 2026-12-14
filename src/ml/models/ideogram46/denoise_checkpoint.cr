require "digest/sha256"
require "json"
require "file_utils"
require "./flow_match"

module ML::Ideogram46
  # Private, single-boundary continuation state for the native 12-step sampler.
  # The latent payload is the exact post-Euler state after original step six.
  class DenoiseCheckpoint
    SCHEMA             = "ideogram46-native-denoise-checkpoint-v1"
    RESUME_STEP        = 6
    TOTAL_STEPS        = FlowMatch::DEFAULT_NUM_STEPS
    CHANNELS           = 128
    MAX_METADATA_BYTES = 64 * 1024

    getter values : Array(Float32)
    getter next_step : Int32

    private def initialize(@values : Array(Float32), @next_step : Int32)
    end

    def self.conditioning_sha256(path : String) : String
      digest = Digest::SHA256.new
      digest.file(path)
      digest.hexfinal
    end

    def self.schedule_sha256(width : Int32, height : Int32) : String
      schedule = FlowMatch.schedule(height, width)
      fingerprint = String.build do |io|
        io << "ideogram46-flow-schedule-v1\n"
        io << width << 'x' << height << '\n'
        schedule.timesteps.each { |value| io << value.unsafe_as(UInt32).to_s(16).rjust(8, '0') }
        io << '\n'
        schedule.step_deltas.each { |value| io << value.unsafe_as(UInt32).to_s(16).rjust(8, '0') }
        io << '\n' << schedule.terminal_timestep.unsafe_as(UInt32).to_s(16).rjust(8, '0')
      end
      Digest::SHA256.hexdigest(fingerprint)
    end

    def self.load(directory : String, width : Int32, height : Int32,
                  conditioning_sha256 : String, schedule_sha256 : String) : self
      validate_geometry!(width, height)
      unless directory.starts_with?('/')
        raise ArgumentError.new("Ideogram resume directory must be absolute")
      end

      directory_info = File.info?(directory, false) ||
                       raise ArgumentError.new("Ideogram resume directory does not exist")
      validate_private_directory!(directory_info)

      metadata_path = File.join(directory, "checkpoint.json")
      _, metadata = read_private_file(metadata_path, MAX_METADATA_BYTES.to_i64)
      manifest = JSON.parse(metadata).as_h
      validate_manifest!(manifest, width, height, conditioning_sha256, schedule_sha256)

      elements = latent_elements(width, height)
      expected_bytes = elements.to_i64 * sizeof(Float32)
      payload_path = File.join(directory, "checkpoint.f32")
      _, payload = read_private_file(payload_path, expected_bytes)
      unless payload.bytesize == expected_bytes
        raise ArgumentError.new("Ideogram resume latent length differs from its declared shape")
      end

      actual_sha256 = Digest::SHA256.hexdigest(payload)
      unless manifest["checkpoint_sha256"].as_s == actual_sha256
        raise ArgumentError.new("Ideogram resume latent checksum mismatch")
      end

      bytes = payload.to_slice
      values = Array(Float32).new(elements) do |index|
        offset = index * sizeof(Float32)
        IO::ByteFormat::LittleEndian.decode(Float32, bytes[offset, sizeof(Float32)])
      end
      unless values.all?(&.finite?)
        raise ArgumentError.new("Ideogram resume latent contains non-finite values")
      end

      new(values, RESUME_STEP)
    rescue ex : KeyError | TypeCastError | JSON::ParseException
      raise ArgumentError.new("Invalid Ideogram resume checkpoint metadata: #{ex.message}")
    end

    def self.write(directory : String, values : Array(Float32), width : Int32, height : Int32,
                   conditioning_sha256 : String, schedule_sha256 : String) : Nil
      validate_geometry!(width, height)
      unless values.size == latent_elements(width, height) && values.all?(&.finite?)
        raise ArgumentError.new("Ideogram preview checkpoint latent shape or values are invalid")
      end
      unless directory.starts_with?('/')
        raise ArgumentError.new("Ideogram checkpoint directory must be absolute")
      end
      directory_info = File.info?(directory, false) ||
                       raise ArgumentError.new("Ideogram checkpoint directory does not exist")
      unless directory_info.directory? && !directory_info.symlink?
        raise ArgumentError.new("Ideogram checkpoint directory must be a real directory")
      end

      File.chmod(directory, 0o700)
      ensure_private_directory!(directory)

      payload = Bytes.new(values.to_unsafe.as(UInt8*), values.size * sizeof(Float32))
      payload_sha256 = Digest::SHA256.hexdigest { |digest| digest.update(payload) }
      manifest = JSON.build do |json|
        json.object do
          json.field "schema", SCHEMA
          json.field "dtype", "F32_LE"
          json.field "phase", "post_euler"
          json.field "width", width
          json.field "height", height
          json.field "latent_rows", (width // 16) * (height // 16)
          json.field "latent_channels", CHANNELS
          json.field "latent_elements", values.size
          json.field "latent_bytes", payload.size
          json.field "completed_steps", RESUME_STEP
          json.field "next_step", RESUME_STEP
          json.field "total_steps", TOTAL_STEPS
          json.field "schedule_sha256", schedule_sha256
          json.field "conditioning_sha256", conditioning_sha256
          json.field "checkpoint_sha256", payload_sha256
        end
      end

      payload_path = File.join(directory, "checkpoint.f32")
      metadata_path = File.join(directory, "checkpoint.json")
      if File.info?(payload_path, false) || File.info?(metadata_path, false)
        raise ArgumentError.new("Ideogram checkpoint output already exists")
      end
      payload_published = false
      metadata_published = false
      begin
        publish_private_file(payload_path, payload)
        payload_published = true
        publish_private_file(metadata_path, manifest.to_slice)
        metadata_published = true
      rescue ex
        File.delete(payload_path) if payload_published && !metadata_published
        raise ex
      end
    end

    private def self.validate_manifest!(manifest : Hash(String, JSON::Any), width : Int32, height : Int32,
                                        conditioning_sha256 : String, schedule_sha256 : String) : Nil
      expected_keys = %w[
        schema dtype phase width height latent_rows latent_channels latent_elements latent_bytes
        completed_steps next_step total_steps schedule_sha256 conditioning_sha256 checkpoint_sha256
      ]
      unless manifest.keys.sort == expected_keys.sort
        raise ArgumentError.new("Ideogram resume checkpoint metadata has unexpected fields")
      end

      elements = latent_elements(width, height)
      expected = {
        "schema"              => SCHEMA,
        "dtype"               => "F32_LE",
        "phase"               => "post_euler",
        "width"               => width.to_i64,
        "height"              => height.to_i64,
        "latent_rows"         => ((width // 16) * (height // 16)).to_i64,
        "latent_channels"     => CHANNELS.to_i64,
        "latent_elements"     => elements.to_i64,
        "latent_bytes"        => (elements.to_i64 * sizeof(Float32)),
        "completed_steps"     => RESUME_STEP.to_i64,
        "next_step"           => RESUME_STEP.to_i64,
        "total_steps"         => TOTAL_STEPS.to_i64,
        "schedule_sha256"     => schedule_sha256,
        "conditioning_sha256" => conditioning_sha256,
      }
      expected.each do |key, value|
        actual = manifest[key]
        valid = case value
                when String
                  actual.as_s == value
                when Int64
                  actual.as_i == value
                else
                  false
                end
        raise ArgumentError.new("Ideogram resume checkpoint #{key} mismatch") unless valid
      end

      unless valid_sha256?(manifest["checkpoint_sha256"].as_s)
        raise ArgumentError.new("Ideogram resume checkpoint checksum is malformed")
      end
    end

    private def self.validate_geometry!(width : Int32, height : Int32) : Nil
      unless width > 0 && height > 0 && width % 16 == 0 && height % 16 == 0
        raise ArgumentError.new("Ideogram checkpoint dimensions must be positive multiples of 16")
      end
      latent_elements(width, height)
    end

    private def self.latent_elements(width : Int32, height : Int32) : Int32
      elements = (width.to_i64 // 16) * (height.to_i64 // 16) * CHANNELS
      bytes = elements * sizeof(Float32)
      unless elements > 0 && elements <= Int32::MAX && bytes <= Int32::MAX
        raise ArgumentError.new("Ideogram checkpoint latent extent is too large")
      end
      elements.to_i32
    end

    private def self.read_private_file(path : String, maximum_or_exact_bytes : Int64) : {File::Info, String}
      info = File.info?(path, false) || raise ArgumentError.new("Ideogram resume checkpoint file is missing")
      unless info.file? && !info.symlink?
        raise ArgumentError.new("Ideogram resume checkpoint files must be regular non-symlink files")
      end
      unless info.permissions.value & 0o077 == 0
        raise ArgumentError.new("Ideogram resume checkpoint files must be private")
      end
      unless info.size <= maximum_or_exact_bytes
        raise ArgumentError.new("Ideogram resume checkpoint file exceeds its declared length")
      end

      file = File.open(path, "rb")
      begin
        opened = file.info
        unless opened.same_file?(info) && opened.size == info.size
          raise ArgumentError.new("Ideogram resume checkpoint changed while opening")
        end
        contents = file.gets_to_end
        unless contents.bytesize == info.size
          raise ArgumentError.new("Ideogram resume checkpoint changed while reading")
        end
        {info, contents}
      ensure
        file.close unless file.closed?
      end
    end

    private def self.validate_private_directory!(info : File::Info) : Nil
      unless info.directory? && !info.symlink?
        raise ArgumentError.new("Ideogram resume path must be a real directory")
      end
      unless info.permissions.value & 0o077 == 0
        raise ArgumentError.new("Ideogram resume directory must be private")
      end
    end

    private def self.ensure_private_directory!(path : String) : Nil
      info = File.info?(path, false) || raise ArgumentError.new("Ideogram checkpoint directory does not exist")
      validate_private_directory!(info)
    end

    private def self.publish_private_file(path : String, bytes : Bytes) : Nil
      raise ArgumentError.new("Ideogram checkpoint output already exists: #{File.basename(path)}") if File.info?(path, false)
      directory = File.dirname(path)
      temporary = File.tempfile("ideogram46-checkpoint-", ".tmp", dir: directory)
      temporary_path = temporary.path
      begin
        temporary.write(bytes)
        temporary.flush
        temporary.close
        File.link(temporary_path, path)
      ensure
        temporary.close unless temporary.closed?
        File.delete(temporary_path) if File.exists?(temporary_path)
      end
    end

    private def self.valid_sha256?(value : String) : Bool
      value.size == 64 && value.each_char.all? { |character| character.ascii_number? || ('a'..'f').includes?(character) }
    end
  end
end
