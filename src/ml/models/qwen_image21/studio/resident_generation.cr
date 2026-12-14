require "../generation_worker_protocol"

module ML::QwenImage21::Studio
  # A serial worker for plain Qwen generation. Its checkpoint identity covers
  # every model file used by the denoise-and-decode route.
  class ResidentGeneration
    alias Checkpoint = Tuple(File::Info, File::Info, File::Info)

    private class StderrTail < IO
      @bytes = Bytes.new(4096)
      @size = 0

      def read(slice : Bytes) : NoReturn
        raise IO::Error.new("Generation worker stderr buffer is write-only")
      end

      def write(slice : Bytes) : Nil
        if slice.size >= @bytes.size
          @bytes.copy_from(slice[-@bytes.size, @bytes.size])
          @size = @bytes.size
        else
          kept = Math.min(@size, @bytes.size - slice.size)
          @bytes[0, kept].move_from(@bytes[@size - kept, kept])
          @bytes[kept, slice.size].copy_from(slice)
          @size = kept + slice.size
        end
      end

      def snapshot : String
        String.new(@bytes[0, @size]).scrub
      end
    end

    @process : Process?
    @stderr : StderrTail?
    @checkpoint : Checkpoint?
    @closed = false
    @mutex = Mutex.new
    @request_mutex = Mutex.new

    def initialize(@executable : String, @gguf : String, @model_dir : String, @cwd : String)
    end

    def generate(request : GenerationWorkerProtocol::Request, *, failure_log : IO? = nil,
                 &on_line : String -> Nil) : {Int64, GenerationWorkerProtocol::Reply, Float64}
      process = nil.as(Process?)
      @request_mutex.synchronize do
        worker_process = @mutex.synchronize do
          raise IO::Error.new("Qwen generation worker is closed") if @closed
          checkpoint = checkpoint_info
          unless same_checkpoint?(checkpoint)
            stop
            @checkpoint = checkpoint
          end
          @process ||= begin
            stderr = StderrTail.new
            child = Process.new(@executable, ["--worker", @gguf, @model_dir], chdir: @cwd,
              env: {
                "COGNI_IMAGE_DENOISE_STOP_AFTER"  => nil,
                "COGNI_IMAGE_DENOISE_RESUME_FROM" => nil,
              },
              input: Process::Redirect::Pipe, output: Process::Redirect::Pipe, error: stderr)
            @stderr = stderr
            child
          end
        end

        stage = :send
        started = Time.instant
        process = worker_process
        worker_process.input.puts request.to_json
        worker_process.input.flush
        stage = :receive
        loop do
          unless line = worker_process.output.gets
            stage = :eof
            raise IO::Error.new("Qwen generation worker exited before replying")
          end
          line = line.chomp
          unless line.starts_with?(GenerationWorkerProtocol::REPLY_PREFIX)
            on_line.call(line)
            next
          end

          stage = :reply
          reply_json = line.byte_slice(GenerationWorkerProtocol::REPLY_PREFIX.bytesize,
            line.bytesize - GenerationWorkerProtocol::REPLY_PREFIX.bytesize)
          reply = GenerationWorkerProtocol::Reply.from_json(reply_json)
          stage = :output
          unless File.file?(request.image_path) && File.size(request.image_path) > 0
            raise IO::Error.new("Qwen generation worker replied without an image")
          end
          validate_latent_dump!(request) if ENV["COGNI_IMAGE_DUMP_GPU_LATENTS"]? == "1"
          elapsed_ms = (Time.instant - started).total_milliseconds
          return {worker_process.pid.to_i64, reply, elapsed_ms}
        end
      rescue ex
        if failed_process = process
          @mutex.synchronize do
            if @process == failed_process
              stop(stage: stage, failure_log: failure_log)
            else
              failure_log.try(&.puts("generation_worker_failure=#{stage}"))
            end
          end
        else
          failure_log.try(&.puts("generation_worker_failure=#{stage}"))
        end
        raise ex
      end
    end

    def unload : Nil
      @mutex.synchronize { stop }
    end

    def close : Nil
      @mutex.synchronize do
        @closed = true
        stop
      end
    end

    private def checkpoint_info : Checkpoint
      vae = File.join(@model_dir, "vae")
      {
        File.info(File.join(vae, "config.json")),
        File.info(File.join(vae, "diffusion_pytorch_model.safetensors")),
        File.info(@gguf),
      }
    end

    private def same_checkpoint?(current : Checkpoint) : Bool
      last = @checkpoint || return false
      current.zip(last).all? do |(now, previous)|
        now.same_file?(previous) && now.size == previous.size && now.modification_time == previous.modification_time
      end
    end

    private def validate_latent_dump!(request : GenerationWorkerProtocol::Request) : Nil
      manifest_path = File.join(request.output_dir, "qwen_image21_latents.json")
      manifest = JSON.parse(File.read(manifest_path))
      unless manifest.as_h? && manifest["format"]?.try(&.as_s?) == "qwen-image21-latents-v1" &&
             manifest["model_id"]?.try(&.as_s?) == "Qwen/Qwen-Image-2.1" &&
             manifest["layout"]?.try(&.as_s?) == "tokens_hwc" &&
             manifest["channels"]?.try(&.as_i?) == 64 &&
             manifest["dtype"]?.try(&.as_s?) == "float32-le" &&
             manifest["scaling"]?.try(&.as_s?) == "diffusers_normalized"
        raise IO::Error.new("Qwen generation worker produced an invalid latent manifest")
      end

      height = manifest["latent_height"]?.try(&.as_i?) || 0_i64
      width = manifest["latent_width"]?.try(&.as_i?) || 0_i64
      unless height.in?(1..256) && width.in?(1..256) && height.even? && width.even? &&
             manifest["image_height"]?.try(&.as_i?) == height * 16 &&
             manifest["image_width"]?.try(&.as_i?) == width * 16
        raise IO::Error.new("Qwen generation worker produced invalid latent dimensions")
      end

      payload_name = manifest["payload"]?.try(&.as_s?)
      unless payload_name && File.basename(payload_name) == payload_name && payload_name != "." && payload_name != ".."
        raise IO::Error.new("Qwen generation worker produced an invalid latent payload path")
      end
      expected_bytes = height * width * 64 * sizeof(Float32)
      unless manifest["payload_bytes"]?.try(&.as_i?) == expected_bytes
        raise IO::Error.new("Qwen generation worker produced an invalid latent payload size")
      end
      payload_path = File.join(request.output_dir, payload_name)
      unless File.file?(payload_path) && File.size(payload_path) == expected_bytes
        raise IO::Error.new("Qwen generation worker produced an incomplete latent payload")
      end

      File.open(payload_path, "r") do |payload|
        buffer = Bytes.new(64 * 1024)
        loop do
          count = payload.read(buffer)
          break if count == 0
          raise IO::Error.new("Qwen generation worker produced a truncated latent payload") unless count % sizeof(Float32) == 0
          (0...count).step(sizeof(Float32)) do |offset|
            value = IO::ByteFormat::LittleEndian.decode(Float32, buffer[offset, sizeof(Float32)])
            raise IO::Error.new("Qwen generation worker produced non-finite latents") unless value.finite?
          end
        end
      end
    end

    private def stop(*, stage : Symbol? = nil, failure_log : IO? = nil) : Nil
      if process = @process
        @process = nil
        stderr, @stderr = @stderr, nil
        kill_sent = false
        begin
          if process.exists?
            process.terminate(graceful: false)
            kill_sent = true
          end
        rescue ex : RuntimeError | IO::Error
          raise ex if process.exists?
        end
        status = process.wait
        if log = failure_log
          if stderr && !(detail = stderr.snapshot).empty?
            log.puts "generation_worker_stderr_tail:"
            log.puts detail
          end
          log.puts "generation_worker_failure=#{stage} generation_worker_pid=#{process.pid} generation_worker_kill_sent=#{kill_sent}"
          if signal = status.exit_signal?
            log.puts "generation_worker_exit_signal=#{signal}"
          else
            log.puts "generation_worker_exit_code=#{status.exit_code}"
          end
        end
      end
    end
  end
end
