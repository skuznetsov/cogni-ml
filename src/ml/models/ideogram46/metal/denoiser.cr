{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "../flow_match"
  require "./text_to_image_block"
  require "./denoiser_boundary"

  module ML::Ideogram46::Metal
    # Single-sample text-to-image denoiser. The text encoder and image decoder
    # are outside this API. Each layer retains its packed checkpoint buffers.
    class Denoiser
      LATENT_CHANNELS = 128
      TEXT_CHANNELS   = 53248
      REFERENCE_CHANNELS = 512
      PIXELS_PER_TOKEN = 16
      LAYERS = 34

      private EULER_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/ideogram46/euler.metal") }}
      private CLEAN_ESTIMATE_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/ideogram46/clean_estimate.metal") }}
      private COMMAND_LAYERS = 8
      private LONG_COMMAND_LAYERS = 2

      private alias View = DenoiserBoundary::F32View
      private alias Checkpoint = ML::Video::CheckpointFile
      private alias Tensor = ML::Video::CheckpointTensor
      private alias DType = ML::GGUF::SafeTensorDType

      struct GenerationResult
        getter latents : Array(Float32)
        getter checkpoint_state : Array(Float32)?

        def initialize(@latents : Array(Float32), @checkpoint_state : Array(Float32)? = nil)
        end
      end

      # Owns the final sample buffer after denoiser scratch and weights are
      # released. The VAE consumes this buffer directly, then the caller
      # releases it after decoding (or after an optional diagnostic dump).
      class ResidentLatent
        getter buffer : ML::MetalBuffer
        getter elements : Int32

        def initialize(@buffer : ML::MetalBuffer, @elements : Int32)
        end

        def release : Nil
          @buffer.release
        end
      end

      private struct SegmentOutput
        getter latents : Array(Float32)?
        getter checkpoint_state : Array(Float32)?
        getter resident_latent : ResidentLatent?

        def initialize(@latents : Array(Float32)? = nil, @checkpoint_state : Array(Float32)? = nil,
                       @resident_latent : ResidentLatent? = nil)
        end
      end

      private def initialize(@boundary : DenoiserBoundary, @layers : Array(TextToImageBlock))
      end

      def self.load(model_dir : String) : self
        ML::Metal::Device.init!
        boundary = DenoiserBoundary.load(model_dir)
        layers = [] of TextToImageBlock
        begin
          LAYERS.times { |layer| layers << TextToImageBlock.load(model_dir, layer) }
          new(boundary, layers)
        rescue ex
          layers.each(&.release)
          boundary.release
          raise ex
        end
      end

      # Cheap shell-driver preflight: reject unsupported direct handoffs before
      # loading the packed denoiser. References remain on the legacy path.
      def self.gpu_resident_eligible?(input : String, width : Int32, height : Int32) : Bool
        return false unless width == 512 && height == 512
        checkpoint = nil.as(Checkpoint?)
        checkpoint = Checkpoint.new(input)
        tensors = checkpoint.not_nil!.tensors
        text = tensors["text"]?
        latent = tensors["latent"]?
        return false unless text && latent && !tensors.has_key?("reference")
        text.dtype == DType::F32 && text.shape.size == 2 &&
          text.shape[1] == TEXT_CHANNELS && text.shape[0] > 0 &&
          latent.dtype == DType::F32 && latent.shape == [1024_i64, LATENT_CHANNELS.to_i64]
      rescue
        false
      ensure
        checkpoint.try(&.close)
      end

      def release : Nil
        @layers.each(&.release)
        @boundary.release
      end

      def generate(input : String, width : Int32, height : Int32, *, tiled_attention : Bool = false,
                   &observe : Int32, Float64 ->) : Array(Float32)
        generate_segment(input, width, height, tiled_attention: tiled_attention,
          start_step: 0, stop_after: FlowMatch::DEFAULT_NUM_STEPS) do |step, seconds|
          observe.call(step, seconds)
        end.latents
      end

      # Runs a bounded interval of the resolution-adjusted schedule.
      # `start_step` and `stop_after` are absolute schedule indices/counts, so a
      # resumed state never renumbers the remaining six scheduler entries.
      def generate_segment(input : String, width : Int32, height : Int32, *, tiled_attention : Bool = false,
                           start_step : Int32, stop_after : Int32,
                           initial_latent : Array(Float32)? = nil,
                           num_steps : Int32 = FlowMatch::DEFAULT_NUM_STEPS,
                           &observe : Int32, Float64 ->) : GenerationResult
        result = run_segment(input, width, height, tiled_attention: tiled_attention,
          start_step: start_step, stop_after: stop_after, initial_latent: initial_latent,
          resident_output: false, num_steps: num_steps) do |step, seconds|
          observe.call(step, seconds)
        end
        GenerationResult.new(result.latents.not_nil!, result.checkpoint_state)
      end

      # Full-schedule standard text-to-image output. The returned buffer is
      # detached from denoiser-owned scratch and remains valid after `release`.
      def generate_resident(input : String, width : Int32, height : Int32, *, tiled_attention : Bool = false,
                            &observe : Int32, Float64 ->) : ResidentLatent
        unless width == 512 && height == 512
          raise ArgumentError.new("GPU-resident Ideogram handoff currently supports 512x512 text-to-image")
        end
        result = run_segment(input, width, height, tiled_attention: tiled_attention,
          start_step: 0, stop_after: FlowMatch::DEFAULT_NUM_STEPS, initial_latent: nil,
          resident_output: true) do |step, seconds|
          observe.call(step, seconds)
        end
        result.resident_latent.not_nil!
      end

      private def run_segment(input : String, width : Int32, height : Int32, *, tiled_attention : Bool,
                              start_step : Int32, stop_after : Int32, initial_latent : Array(Float32)?,
                              resident_output : Bool, num_steps : Int32 = FlowMatch::DEFAULT_NUM_STEPS,
                              &observe : Int32, Float64 ->) : SegmentOutput
        unless width > 0 && height > 0 && width % PIXELS_PER_TOKEN == 0 && height % PIXELS_PER_TOKEN == 0
          raise ArgumentError.new("Ideogram width and height must be positive multiples of 16")
        end
        if resident_output && (start_step != 0 || stop_after != FlowMatch::DEFAULT_NUM_STEPS || initial_latent)
          raise ArgumentError.new("GPU-resident Ideogram handoff does not support preview or resume")
        end
        image_rows = (width.to_i64 // PIXELS_PER_TOKEN) * (height.to_i64 // PIXELS_PER_TOKEN)
        unless image_rows * LATENT_CHANNELS <= Int32::MAX
          raise ArgumentError.new("Ideogram latent extent is too large")
        end
        image_tokens = image_rows.to_i32
        schedule = FlowMatch.schedule(height, width, num_steps: num_steps)
        unless start_step >= 0 && start_step < schedule.step_count &&
               stop_after > start_step && stop_after <= schedule.step_count
          raise ArgumentError.new("Invalid Ideogram denoise schedule interval")
        end
        inputs = Checkpoint.new(input)
        buffers = [] of ML::MetalBuffer
        boundary_work = nil
        block_work = nil
        begin
          tensors = inputs.tensors
          text_info = tensors["text"]
          text_rows = text_info.shape.first? || 0_i64
          unless text_rows > 0 && text_rows * TEXT_CHANNELS <= Int32::MAX
            raise ArgumentError.new("Invalid Ideogram text feature extent")
          end
          text_tokens = text_rows.to_i32
          reference_info = tensors["reference"]?
          if resident_output && reference_info
            raise ArgumentError.new("GPU-resident Ideogram handoff currently requires text-to-image without references")
          end
          reference_tokens = if reference_info
                               reference_rows = reference_info.shape.first? || 0_i64
                               unless reference_info.dtype == DType::F32 &&
                                      reference_info.shape == [reference_rows, REFERENCE_CHANNELS.to_i64]
                                 raise ArgumentError.new("Invalid Ideogram reference feature shape or dtype")
                               end
                               DenoiserBoundary.reference_tokens_from_rows(reference_rows)
                             else
                               0
                             end
          token_layout = DenoiserBoundary::TokenLayout.new(text_tokens, reference_tokens, image_tokens)
          tokens = token_layout.total_tokens
          text = upload(inputs, text_info, DType::F32, [text_rows, TEXT_CHANNELS.to_i64], buffers)
          positions = upload_positions(token_layout, width // PIXELS_PER_TOKEN, buffers)
          reference = if info = reference_info
                        upload(inputs, info, DType::F32,
                          [reference_tokens.to_i64, REFERENCE_CHANNELS.to_i64], buffers)
                      end
          latent = upload(inputs, tensors["latent"], DType::F32, [image_rows, LATENT_CHANNELS.to_i64], buffers)
          if restored = initial_latent
            expected_elements = image_rows * LATENT_CHANNELS
            unless start_step > 0 && restored.size == expected_elements && restored.all?(&.finite?)
              raise ArgumentError.new("Invalid Ideogram restored latent shape, step, or values")
            end
            latent.write_bytes(restored.to_unsafe.as(UInt8*), restored.size * sizeof(Float32))
          elsif start_step != 0
            raise ArgumentError.new("Ideogram resumed denoising requires a restored latent")
          end
          inputs.close

          velocity = allocate(image_rows * LATENT_CHANNELS, buffers)
          clean_estimate = stop_after < schedule.step_count ?
                             allocate(image_rows * LATENT_CHANNELS, buffers) : nil
          adaln = allocate(TextToImageBlock::ADALN_DIM.to_i64, buffers)
          hidden_a = allocate(tokens.to_i64 * TextToImageBlock::HIDDEN, buffers)
          hidden_b = allocate(tokens.to_i64 * TextToImageBlock::HIDDEN, buffers)
          long_square = width == 1024 && height == 1024
          block_work = TextToImageBlock::Workspace.new(tokens,
            long_text_to_image: long_square && reference_tokens == 0)
          # Bound command duration on both attention paths at this resolution.
          command_layers = long_square ? LONG_COMMAND_LAYERS : COMMAND_LAYERS
          boundary_work = DenoiserBoundary::Workspace.new(text_tokens, image_tokens, reference_tokens)
          profile = ENV["IDEOGRAM46_STEP_TIMING"]? == "1"
          step_directory = ENV["IDEOGRAM46_STEP_LATENT_DIR"]?
          # A pre-existing directory could mix requests or overwrite a trace.
          Dir.mkdir(step_directory, 0o700) if step_directory
          (start_step...stop_after).each do |step|
            timestep = schedule.timesteps[step]
            started = Time.instant
            first = 0
            gpu_seconds = 0.0
            while first < @layers.size
              limit = Math.min(first + command_layers, @layers.size)
              gpu_seconds += command_batch(profile) do |encoder|
                if first == 0
                  @boundary.encode_input(encoder, View.new(text), View.new(latent), timestep,
                    View.new(hidden_a), View.new(adaln), boundary_work, reference.try { |buffer| View.new(buffer) })
                end
                (first...limit).each do |index|
                  @layers[index].encode(encoder, hidden_a, adaln, positions, hidden_b, block_work,
                    tiled_attention: tiled_attention)
                  hidden_a, hidden_b = hidden_b, hidden_a
                end
                if limit == @layers.size
                  @boundary.encode_output(encoder, View.new(hidden_a), View.new(adaln), View.new(velocity), boundary_work)
                  if step + 1 == stop_after
                    if clean = clean_estimate
                      encode_clean_estimate(encoder, latent, velocity, clean,
                        image_tokens * LATENT_CHANNELS, timestep)
                    end
                  end
                  encode_euler(encoder, latent, velocity, image_tokens * LATENT_CHANNELS, schedule.step_deltas[step])
                end
              end
              first = limit
            end
            observe.call(step, (Time.instant - started).total_seconds)
            if profile
              count = (@layers.size + command_layers - 1) // command_layers
              puts "ideogram_step_gpu index=#{step} command_buffers=#{count} gpu_seconds=#{gpu_seconds}"
            end
            if directory = step_directory
              # Euler has completed in the last synchronous command. Read the
              # shared buffer here, before another step can write to it.
              payload = Bytes.new(latent.contents.as(UInt8*), image_tokens * LATENT_CHANNELS * sizeof(Float32))
              File.write(File.join(directory, "step-#{step.to_s.rjust(3, '0')}.bin"), payload)
            end
          end
          if resident_output
            buffers.delete(latent)
            SegmentOutput.new(resident_latent: ResidentLatent.new(latent, image_tokens * LATENT_CHANNELS))
          else
            state = latent.read(image_tokens * LATENT_CHANNELS)
            raise "Ideogram denoiser produced non-finite latents" unless state.all?(&.finite?)
            if clean = clean_estimate
              preview = clean.read(image_tokens * LATENT_CHANNELS)
              raise "Ideogram clean estimate produced non-finite latents" unless preview.all?(&.finite?)
              SegmentOutput.new(preview, state)
            else
              SegmentOutput.new(state)
            end
          end
        ensure
          block_work.try(&.release)
          boundary_work.try(&.release)
          buffers.each(&.release)
          inputs.close
        end
      end

      private def command_batch(profile : Bool, & : ML::Metal::ComputeEncoder ->) : Float64
        command = ML::Metal::CommandBuffer.new
        begin
          encoder = ML::Metal::ComputeEncoder.new(command)
          begin
            yield encoder
          ensure
            encoder.end_encoding
          end
          if profile
            command.commit_and_wait_gpu_elapsed_seconds
          else
            command.commit_and_wait
            0.0
          end
        ensure
          command.discard unless command.committed?
        end
      end

      private def upload(checkpoint : Checkpoint, info : Tensor, dtype : DType, shape : Array(Int64),
                         buffers : Array(ML::MetalBuffer)) : ML::MetalBuffer
        unless info.dtype == dtype && info.shape == shape
          raise ArgumentError.new("Invalid Ideogram input #{info.name} shape or dtype")
        end
        buffer = allocate(info.n_elements, buffers)
        checkpoint.copy_raw(info, Bytes.new(buffer.contents.as(UInt8*), info.data_bytes.to_i32))
        buffer
      end

      private def allocate(elements : Int64, buffers : Array(ML::MetalBuffer)) : ML::MetalBuffer
        bytes = elements * sizeof(Float32)
        raise ArgumentError.new("Ideogram buffer exceeds the supported byte extent") if bytes > Int32::MAX
        ML::MetalBuffer.new(bytes).tap { |buffer| buffers << buffer }
      end

      private def upload_positions(layout : DenoiserBoundary::TokenLayout, grid_width : Int32,
                                   buffers : Array(ML::MetalBuffer)) : ML::MetalBuffer
        data = layout.position_ids(grid_width)
        count = data.size
        target = allocate(count.to_i64, buffers)
        target.write_bytes(data.to_unsafe.as(UInt8*), count * sizeof(Int32))
        target
      end

      private def encode_euler(encoder : ML::Metal::ComputeEncoder, sample : ML::MetalBuffer,
                               velocity : ML::MetalBuffer, count : Int32, delta : Float32) : Nil
        pipeline = ML::Metal::PipelineCache.get_or_compile("ideogram46_euler_step", EULER_SOURCE)
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(sample, 0, ML::Metal::BufferAccess::ReadWrite)
        encoder.set_buffer(velocity, 1)
        encoder.set_value(count.to_u32, 2)
        encoder.set_value(delta, 3)
        encoder.dispatch_1d(count)
      end

      private def encode_clean_estimate(encoder : ML::Metal::ComputeEncoder, sample : ML::MetalBuffer,
                                        velocity : ML::MetalBuffer, clean : ML::MetalBuffer,
                                        count : Int32, timestep : Float32) : Nil
        pipeline = ML::Metal::PipelineCache.get_or_compile("ideogram46_clean_estimate", CLEAN_ESTIMATE_SOURCE)
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(sample, 0)
        encoder.set_buffer(velocity, 1)
        encoder.set_buffer(clean, 2, ML::Metal::BufferAccess::Write)
        encoder.set_value(count.to_u32, 3)
        encoder.set_value(timestep, 4)
        encoder.dispatch_1d(count)
      end
    end
  end
{% end %}
