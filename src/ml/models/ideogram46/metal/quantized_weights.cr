{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "./quantized_projection"
  require "../../../video/checkpoint"

  module ML::Ideogram46::Metal
    # Owns a projection's original checkpoint bytes and its quantization data.
    # GPU commands using these buffers must complete before release.
    class QuantizedWeights
      private alias DType = ML::GGUF::SafeTensorDType
      private alias Tensor = ML::Video::CheckpointTensor
      private alias Checkpoint = ML::Video::CheckpointFile
      private alias View = QuantizedProjection::View

      private def initialize(@weight : ML::MetalBuffer, @scales : ML::MetalBuffer,
                             @codebook : ML::MetalBuffer?, @in_dim : Int32, @out_dim : Int32)
      end

      def self.load(path : String, projection : String, in_dim : Int32, out_dim : Int32) : self
        unless in_dim > 0 && in_dim % 32 == 0 && out_dim > 0
          raise ArgumentError.new("Invalid Ideogram projection dimensions")
        end
        shape = [out_dim.to_i64, in_dim.to_i64]
        count = in_dim.to_i64 * out_dim
        file = Checkpoint.new(path, allow_packed: true)
        buffers = [] of ML::MetalBuffer
        begin
          tensors = file.tensors
          prefix = "#{projection}.weight"
          weight = tensors[prefix]? || raise ArgumentError.new("Missing checkpoint tensor #{prefix}")
          codebook = nil
          case weight.dtype
          when .f8_e4_m3?
            validate!(weight, DType::F8_E4M3, shape)
            scales = require_tensor(tensors, "#{prefix}_scale", DType::F32, [shape[0]])
          when .u8?
            unless in_dim % 64 == 0
              raise ArgumentError.new("Ideogram NF4 input size must be a multiple of 64")
            end
            validate!(weight, DType::U8, [count // 2, 1_i64])
            scales = require_tensor(tensors, "#{prefix}.absmax", DType::F32, [count // 64])
            codebook = require_tensor(tensors, "#{prefix}.quant_map", DType::F32, [16_i64])
            validate_nf4_state!(file, tensors, prefix, shape)
          else
            raise ArgumentError.new("Unsupported Ideogram projection dtype #{weight.dtype}")
          end
          buffers << upload(file, weight)
          buffers << upload(file, scales)
          buffers << upload(file, codebook) if codebook
          new(buffers[0], buffers[1], buffers[2]?, in_dim, out_dim)
        rescue ex
          buffers.each(&.release)
          raise ex
        ensure
          file.close
        end
      end

      def encode(encoder : ML::Metal::ComputeEncoder, input : View, output : View, tokens : Int32,
                 *, bf16_output : Bool = false) : Nil
        if codebook = @codebook
          QuantizedProjection.encode_nf4(encoder, View.new(@weight), View.new(@scales), View.new(codebook),
            input, output, @in_dim, @out_dim, tokens, bf16_output: bf16_output)
        else
          QuantizedProjection.encode_fp8(encoder, View.new(@weight), View.new(@scales),
            input, output, @in_dim, @out_dim, tokens, bf16_output: bf16_output)
        end
      end

      def release : Nil
        @weight.release
        @scales.release
        @codebook.try &.release
      end

      private def self.validate!(info : Tensor, dtype : DType, shape : Array(Int64)) : Nil
        unless info.dtype == dtype && info.shape == shape
          raise ArgumentError.new("Invalid weight shape or dtype for #{info.name}")
        end
      end

      private def self.require_tensor(tensors : Hash(String, Tensor), name : String,
                                      dtype : DType, shape : Array(Int64)) : Tensor
        info = tensors[name]? || raise ArgumentError.new("Missing checkpoint tensor #{name}")
        validate!(info, dtype, shape)
        info
      end

      private def self.validate_nf4_state!(file : Checkpoint, tensors : Hash(String, Tensor),
                                           prefix : String, shape : Array(Int64)) : Nil
        name = "#{prefix}.quant_state.bitsandbytes__nf4"
        info = tensors[name]? || raise ArgumentError.new("Missing checkpoint tensor #{name}")
        unless info.dtype.u8? && info.shape.size == 1 && info.data_bytes <= 1024
          raise ArgumentError.new("Invalid NF4 quantization state in #{name}")
        end
        bytes = Bytes.new(info.data_bytes.to_i32)
        file.copy_raw(info, bytes)
        data = JSON.parse(String.new(bytes)).as_h
        unless data.size == 4 && data["quant_type"]?.try(&.as_s?) == "nf4" &&
               data["blocksize"]?.try(&.as_i64?) == 64 && data["dtype"]?.try(&.as_s?) == "float32" &&
               data["shape"]?.try(&.as_a?).try(&.map(&.as_i64?)) == shape
          raise ArgumentError.new("Unsupported NF4 quantization state in #{name}")
        end
      end

      private def self.upload(file : Checkpoint, info : Tensor) : ML::MetalBuffer
        buffer = ML::MetalBuffer.new(info.data_bytes)
        begin
          file.copy_raw(info, Bytes.new(buffer.contents.as(UInt8*), info.data_bytes.to_i32))
        rescue ex
          buffer.release
          raise ex
        end
        buffer
      end
    end
  end
{% end %}
