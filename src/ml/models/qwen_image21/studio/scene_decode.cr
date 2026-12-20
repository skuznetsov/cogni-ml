require "file_utils"
require "uuid"
require "../../../core/png_decode"

module ML::QwenImage21::Studio
  # A separately configured, one-shot native codec. Never accept paths from requests.
  class SceneDecode
    class UnavailableError < Exception
    end

    class BusyError < Exception
    end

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
      acquired = @mutex.synchronize do
        if @busy
          false
        else
          @busy = true
          true
        end
      end
      raise BusyError.new("another scene decode is running") unless acquired
      begin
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
        @mutex.synchronize { @busy = false }
      end
    end
  end
end
