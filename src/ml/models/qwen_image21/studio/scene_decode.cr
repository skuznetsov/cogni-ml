require "file_utils"
require "uuid"
require "../../../core/png_decode"
require "./scene_cutout_decoder"

module ML::QwenImage21::Studio
  # Serialize the one-shot codec and the resident layered renderer.
  # Only server configuration can supply executables or weights.
  class SceneDecode
    class UnavailableError < Exception
    end

    class BusyError < Exception
    end

    @cutout : SceneCutoutDecoder?

    def initialize(@tmp : String)
      @executable = ENV["COGNI_IMAGE_SCENE_CODEC"]?
      @models = {
        "qwen"     => ENV["COGNI_IMAGE_SCENE_QWEN_DIR"]?,
        "ideogram" => ENV["IDEOGRAM46_BF16_MODEL_DIR"]?,
      }
      @mutex = Mutex.new
      @busy = false
    end

    def available?(codec : String) : Bool
      executable = @executable
      model = @models[codec]?
      !!(executable && executable.starts_with?("/") && File.file?(executable) &&
        File::Info.executable?(executable) && model && model.starts_with?("/") && File.directory?(model))
    end

    def decode(codec : String, latent : Bytes, side : Int32 = 192) : Bytes
      raise ArgumentError.new("invalid scene dimensions") unless side.in?({192, 512})
      raise UnavailableError.new("scene decoder is unavailable") unless available?(codec)
      exclusive do
        directory = File.join(@tmp, "scene-#{UUID.random}")
        Dir.mkdir(directory)
        input = File.join(directory, "scene.f32")
        File.write(input, latent)
        process = Process.new(@executable.not_nil!, ["decode", codec, @models[codec].not_nil!, side.to_s, directory, input],
          output: Process::Redirect::Close, error: Process::Redirect::Close)
        raise UnavailableError.new("scene decoder failed") unless process.wait.success?
        output = File.join(directory, "scene.png")
        unless File.file?(output) && File.size(output) <= 4 * 1024 * 1024
          raise UnavailableError.new("scene decoder output is missing or too large")
        end
        image = ML::PNG.read_rgba(output, max_side: side)
        unless image[:width] == side && image[:height] == side
          raise UnavailableError.new("scene decoder returned invalid dimensions")
        end
        File.read(output).to_slice.dup
      rescue ex : IO::Error | File::Error | ArgumentError
        raise UnavailableError.new("scene decoder failed")
      ensure
        FileUtils.rm_rf(directory) if directory && Dir.exists?(directory)
      end
    end

    def decode_cutout(codec : String, packet : Bytes) : Bytes
      model = @models[codec]?
      unless model && model.starts_with?("/") && File.directory?(model)
        raise UnavailableError.new("layered scene decoder is unavailable")
      end
      exclusive do
        lease = ML::Metal::ProcessLease.acquire(wait_timeout: 1.second)
        if @cutout.try(&.codec) != codec
          @cutout = nil
          GC.collect
          @cutout = SceneCutoutDecoder.new(codec, model)
        end
        pixels = @cutout.not_nil!.render(packet)
        path = File.join(@tmp, "scene-#{UUID.random}.png")
        ML::PNG.write(path, pixels, SceneCutout::SIDE, SceneCutout::SIDE, alpha: true)
        File.read(path).to_slice.dup
      rescue ex : ML::Metal::ProcessLease::Unavailable
        raise BusyError.new("Metal is busy")
      rescue ex
        @cutout = nil
        STDERR.puts "Layered scene decode failed: #{ex.message}"
        raise UnavailableError.new("layered scene decode failed")
      ensure
        lease.try(&.close)
        File.delete?(path) if path
      end
    end

    private def exclusive(&)
      @mutex.synchronize do
        raise BusyError.new("another scene decode is running") if @busy
        @busy = true
      end
      begin
        yield
      ensure
        @mutex.synchronize { @busy = false }
      end
    end
  end
end
