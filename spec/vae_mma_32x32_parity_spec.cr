require "spec"
require "../src/ml/models/ideogram46/metal/vae_decode"
require "../src/ml/metal/process_lease"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  describe "VAE 32x32 MMA convolution" do
    it "matches the original MMA bytes across tiles, row slices and fallback shapes" do
      options = %w(COGNI_IMAGE_VAE_CONV_CONTIGUOUS COGNI_IMAGE_VAE_IMPLICIT_MMA COGNI_IMAGE_VAE_IMPLICIT_MMA_WIDE COGNI_IMAGE_VAE_IMPLICIT_MMA_32X32)
      previous = options.map { |option| ENV[option]? }
      lease = ML::Metal::ProcessLease.acquire
      begin
        unless ML::Metal::Device.init! && ML::Metal::Device.instance.name == "Apple M2 Max"
          pending! "Metal convolution A/B requires Apple M2 Max"
          next
        end

        options[0..2].each { |option| ENV[option] = "1" }
        # Include channel counts divisible by 16 but not 32, and a strided fallback.
        { {7, 9, 16, 144, 1, true}, {5, 13, 48, 64, 1, false},
         {8, 11, 32, 144, 1, true}, {7, 9, 16, 64, 2, false},
         {5, 7, 3, 64, 1, true} }.each do |height, width, cin, cout, stride, with_bias|
          input_shape = ML::Shape.new(1, height, width, cin)
          input_values = Array(Float32).new(input_shape.numel) { |i| (i * 23 % 101 - 50) * 0.013_f32 }
          input = ML::Tensor.from_array(input_values, input_shape).to_gpu
          weight_shape = ML::Shape.new(cout, cin, 3, 3)
          weights = Array(Float32).new(weight_shape.numel) { |i| (i * 17 % 113 - 56) * 0.007_f32 }
          weight, packed = ML::NN::GPUOps.image_vae_conv2d_weights(weights, weight_shape)
          packed.should be_true
          bias = if with_bias
                   values = Array(Float32).new(cout) { |i| (i * 7 % 37 - 18) * 0.011_f32 }
                   ML::Tensor.from_array(values, ML::Shape.new(cout)).to_gpu
                 end
          out_h = (height + 2 - 3) // stride + 1
          out_w = (width + 2 - 3) // stride + 1
          shape = ML::Shape.new(1, out_h, out_w, cout)

          outputs = {"0", "1"}.map do |mode|
            ENV[options[3]] = mode
            expected = mode == "1" && stride == 1 && cin != 3
            ML::NN::GPUOps.image_vae_mma_32x32?(stride, 1, cin, cout).should eq(expected)
            output = ML::Tensor.from_array(Array(Float32).new(shape.numel, Float32::NAN), shape).to_gpu
            ML::NN::GPUOps.conv2d_forward(input, weight, bias, output,
              stride: stride, padding: 1, rows_per_command: 3, channel_contiguous: packed)
            values = output.to_cpu!.cpu_data.not_nil!
            values.size.should eq(shape.numel)
            values.all?(&.finite?).should be_true
            # Compare the raw Float32 representation, including signed zero.
            values.map { |value| value.unsafe_as(UInt32) }
          end
          outputs[1].should eq(outputs[0])
        end
      ensure
        options.zip(previous).each do |option, value|
          if value
            ENV[option] = value
          else
            ENV.delete(option)
          end
        end
        lease.close
      end
    end
  end
{% end %}
