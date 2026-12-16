require "./spec_helper"
require "../src/ml/metal/process_lease"

describe "Qwen Image 2.1 LayerNorm reduction" do
  it "publishes the sum without overwriting any SIMD group's partial" do
    pending!("Metal is unavailable") unless ML::Metal::Device.init!

    # Inspect the production reducer immediately after publication. The old
    # implementation replaced partial 0 with the total even on a quiet GPU.
    # This catches that alias without relying on a particular scheduling skew.
    source = File.read(Path[__DIR__] / "../src/ml/metal/kernels/qwen_image21/qwen_image21.metal")
    probe = <<-METAL

      kernel void qi21_reduction_probe(
          device float* output [[buffer(0)]],
          uint tid [[thread_index_in_threadgroup]],
          uint lane [[thread_index_in_simdgroup]],
          uint group [[simdgroup_index_in_threadgroup]],
          uint threads [[threads_per_threadgroup]]) {
          const uint groups = (threads + 31) / 32;
          threadgroup float partials[QI21_MAX_SIMDGROUPS + 1];
          float total = qi21_reduce_sum(float(group + 1), partials, tid, lane, group, groups);
          if (lane == 0) {
              output[2 * group] = partials[group];
              output[2 * group + 1] = total;
          }
      }
      METAL

    lease = ML::Metal::ProcessLease.acquire
    begin
      pipeline = ML::Metal::ComputePipeline.new("qi21_reduction_probe", source + probe)
      pipeline.thread_execution_width.should eq(32)
      threads = 256
      groups = threads // 32
      output = ML::MetalBuffer.from_array(Array.new(2 * groups, Float32::NAN))
      command = ML::Metal::CommandBuffer.new
      encoder = ML::Metal::ComputeEncoder.new(command)
      begin
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(output, 0, ML::Metal::BufferAccess::Write)
        encoder.dispatch_threadgroups({1, 1, 1}, {threads, 1, 1})
      ensure
        encoder.end_encoding
      end
      command.commit_and_wait

      values = output.read(2 * groups)
      total = 32 * groups * (groups + 1) // 2
      groups.times do |group|
        values[2 * group].should eq((32 * (group + 1)).to_f32)
        values[2 * group + 1].should eq(total.to_f32)
      end

      # The largest group count needs a 33rd float for the broadcast.
      {"qi21_layernorm_modulate_gate", "qi21_residual_layernorm_modulate_gate", "qi21_final_layernorm_scale"}.each do |name|
        caller = ML::Metal::ComputePipeline.new(name, source)
        caller.static_threadgroup_memory_length.should be >= 33 * sizeof(Float32)
      end
    ensure
      output.try &.release
      lease.close
    end
  end
end
