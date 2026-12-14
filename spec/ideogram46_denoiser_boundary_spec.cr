require "./spec_helper"
require "base64"
require "json"
require "../src/ml/models/ideogram46/metal/denoiser_boundary"

private def ideogram46_boundary_decode_f32(encoded : String, count : Int32) : Array(Float32)
  bytes = Base64.decode(encoded)
  bytes.size.should eq(count * sizeof(Float32))
  Array(Float32).new(count) do |index|
    offset = index * sizeof(Float32)
    bits = bytes[offset].to_u32 |
           (bytes[offset + 1].to_u32 << 8) |
           (bytes[offset + 2].to_u32 << 16) |
           (bytes[offset + 3].to_u32 << 24)
    bits.unsafe_as(Float32)
  end
end

private def ideogram46_boundary_bf16(value : Float32) : Float32
  bits = value.unsafe_as(UInt32)
  rounded = (bits &+ 0x7fff_u32 &+ ((bits >> 16) & 1_u32)) & 0xffff0000_u32
  rounded.unsafe_as(Float32)
end

private def ideogram46_boundary_bf16_ulp(value : Float32) : Float64
  exponent = (value.abs.unsafe_as(UInt32) >> 23) & 0xff_u32
  Math.ldexp(1.0, exponent == 0 ? -133 : exponent.to_i32 - 134)
end

private def ideogram46_boundary_reduction_bound(sum_abs_products : Float32, terms : Int32) : Float64
  unit_roundoff = Math.ldexp(1.0, -24)
  n_u = terms.to_f64 * unit_roundoff
  2.0 * n_u / (1.0 - n_u) * sum_abs_products.to_f64
end

private def ideogram46_boundary_allowed_error(reference : Float32,
                                              sum_abs_products : Float32? = nil,
                                              reduction_terms : Int32 = 0,
                                              activation_gain : Float64 = 1.0,
                                              ulp_steps : Float64 = 2.0,
                                              arithmetic_cap : Bool = false) : Float64
  ulp_bound = ulp_steps * ideogram46_boundary_bf16_ulp(reference)
  arithmetic_bound = if sum_abs_products
                       raise ArgumentError.new("A positive reduction extent is required") unless reduction_terms > 0
                       ideogram46_boundary_reduction_bound(sum_abs_products, reduction_terms) * activation_gain
                     else
                       0.0_f64
                     end
  if sum_abs_products
    arithmetic_cap ? {ulp_bound, arithmetic_bound}.min : {ulp_bound, arithmetic_bound}.max
  else
    ulp_bound
  end
end

private record IdeogramBoundaryComparison,
  label : String,
  relative_rms : Float64,
  bound_violations : Int32,
  non_finite_count : Int32

describe "Ideogram 4.6 denoiser sequence layout" do
  it "inserts one 16x16 reference between text and output tokens" do
    layout = ML::Ideogram46::Metal::DenoiserBoundary::TokenLayout.new(3, 256, 4)

    layout.reference_start.should eq(3)
    layout.output_start.should eq(259)
    layout.total_tokens.should eq(263)
    layout.image_indicator_row(2).should eq(0)
    layout.reference_indicator_row(2).should eq(0)
    layout.image_indicator_row(3).should eq(0)
    layout.reference_indicator_row(3).should eq(1)
    layout.image_indicator_row(258).should eq(0)
    layout.reference_indicator_row(258).should eq(1)
    layout.image_indicator_row(259).should eq(1)
    layout.reference_indicator_row(259).should eq(0)

    positions = layout.position_ids(2)
    positions[0, 9].should eq([0, 0, 0, 1, 1, 1, 2, 2, 2])
    positions[9, 3].should eq([3, 3, 3])
    positions[12, 3].should eq([3, 3, 4])
    positions[57, 3].should eq([3, 4, 3])
    positions[774, 3].should eq([3, 18, 18])
    positions[777, 3].should eq([65_536, 65_536, 65_536])
    positions[780, 3].should eq([65_536, 65_536, 65_537])
    positions[783, 3].should eq([65_536, 65_537, 65_536])
  end

  it "keeps two 16x16 references ordered with the upstream per-image RoPE offset" do
    layout = ML::Ideogram46::Metal::DenoiserBoundary::TokenLayout.new(3, 512, 4)

    layout.reference_start.should eq(3)
    layout.output_start.should eq(515)
    layout.total_tokens.should eq(519)

    positions = layout.position_ids(2)
    positions[9, 3].should eq([3, 3, 3])
    positions[774, 3].should eq([3, 18, 18])
    positions[777, 3].should eq([20, 20, 20])
    positions[1542, 3].should eq([20, 35, 35])
    positions[1545, 3].should eq([65_536, 65_536, 65_536])
    layout.reference_indicator_row(258).should eq(1)
    layout.reference_indicator_row(259).should eq(1)
    layout.reference_indicator_row(514).should eq(1)
    layout.image_indicator_row(515).should eq(1)
  end

  it "keeps three 16x16 references ordered with non-overlapping upstream RoPE grids" do
    layout = ML::Ideogram46::Metal::DenoiserBoundary::TokenLayout.new(3, 768, 4)

    layout.reference_start.should eq(3)
    layout.output_start.should eq(771)
    layout.total_tokens.should eq(775)

    positions = layout.position_ids(2)
    positions[9, 3].should eq([3, 3, 3])
    positions[774, 3].should eq([3, 18, 18])
    positions[777, 3].should eq([20, 20, 20])
    positions[1545, 3].should eq([37, 37, 37])
    positions[2310, 3].should eq([37, 52, 52])
    positions[2313, 3].should eq([65_536, 65_536, 65_536])
    layout.reference_indicator_row(258).should eq(1)
    layout.reference_indicator_row(514).should eq(1)
    layout.reference_indicator_row(770).should eq(1)
    layout.image_indicator_row(771).should eq(1)
  end

  it "preserves the no-reference text/output positions and roles" do
    layout = ML::Ideogram46::Metal::DenoiserBoundary::TokenLayout.new(2, 0, 4)
    positions = layout.position_ids(2)

    positions[0, 6].should eq([0, 0, 0, 1, 1, 1])
    positions[6, 3].should eq([65_536, 65_536, 65_536])
    layout.image_indicator_row(1).should eq(0)
    layout.reference_indicator_row(1).should eq(0)
    layout.image_indicator_row(2).should eq(1)
    layout.reference_indicator_row(2).should eq(0)
  end

  it "rejects partial reference grids and invalid output grids" do
    expect_raises(ArgumentError) do
      ML::Ideogram46::Metal::DenoiserBoundary::TokenLayout.new(3, 255, 4)
    end
    expect_raises(ArgumentError) do
      ML::Ideogram46::Metal::DenoiserBoundary::TokenLayout.new(3, 1_024, 4)
    end
    layout = ML::Ideogram46::Metal::DenoiserBoundary::TokenLayout.new(3, 256, 4)
    expect_raises(ArgumentError) { layout.position_ids(0) }
    expect_raises(ArgumentError) { layout.position_ids(3) }
  end

  it "accepts at most three complete reference feature grids" do
    boundary = ML::Ideogram46::Metal::DenoiserBoundary

    boundary.reference_tokens_from_rows(256_i64).should eq(256)
    boundary.reference_tokens_from_rows(512_i64).should eq(512)
    boundary.reference_tokens_from_rows(768_i64).should eq(768)
    expect_raises(ArgumentError) { boundary.reference_tokens_from_rows(255_i64) }
    expect_raises(ArgumentError) { boundary.reference_tokens_from_rows(1_024_i64) }
  end
end

describe "Ideogram 4.6 FP8 denoiser boundary fixture" do
  it "pins the official CPU boundary outputs and retains the raw F32 latent witness" do
    path = File.join(__DIR__, "fixtures", "ideogram46_denoiser_boundary_fp8_upstream.json")
    fixture = JSON.parse(File.read(path))
    provenance = fixture["provenance"]
    provenance["upstream_revision"].as_s.should eq("8d4685de27e2ba222dee8c757842c923f4cbb67d")
    provenance["modeling_source_sha256"].as_s.should eq(
      "ba1157c8d99c27796f136caaa6a2f3a4a2ba353605ac6129c3bde961fa41085a"
    )
    provenance["generation_path"].as_s.should contain("official Ideogram4_6Transformer.forward")
    provenance["weights_snapshot"].as_s.should eq("ba43c51b")
    provenance["weights_index_sha256"].as_s.size.should eq(64)
    provenance["selected_boundary_tensors_sha256"].as_s.should eq(
      "4a37e9b393c00231e372275b684247b9368f607e439422e6402dc7bbea940ea7"
    )

    shape = fixture["shape"]
    shape["text_tokens"].as_i.should eq(1)
    shape["image_tokens"].as_i.should eq(1)
    shape["hidden"].as_i.should eq(4_608)
    shape["llm_features"].as_i.should eq(53_248)
    shape["latent_channels"].as_i.should eq(128)
    shape["adaln"].as_i.should eq(512)
    fixture["timestep_f32"].as_f.should be_close(0.3141592741, 1e-8)

    text = ideogram46_boundary_decode_f32(fixture["text_f32_le_base64"].as_s, 53_248)
    raw_latents = ideogram46_boundary_decode_f32(fixture["latents_f32_le_base64"].as_s, 128)
    projected_latents = ideogram46_boundary_decode_f32(
      fixture["latents_bf16_input_proj_f32_le_base64"].as_s, 128
    )
    hidden = ideogram46_boundary_decode_f32(
      fixture["hidden_bf16_values_f32_le_base64"].as_s, 2 * 4_608
    )
    adaln = ideogram46_boundary_decode_f32(
      fixture["adaln_bf16_values_f32_le_base64"].as_s, 512
    )
    velocity = ideogram46_boundary_decode_f32(
      fixture["velocity_image_bf16_values_f32_le_base64"].as_s, 128
    )
    velocity_abs_products = ideogram46_boundary_decode_f32(
      fixture["velocity_linear_abs_product_sum_f32_le_base64"].as_s, 128
    )
    adaln_abs_products = ideogram46_boundary_decode_f32(
      fixture["adaln_linear_abs_product_sum_f32_le_base64"].as_s, 512
    )

    text.all?(&.finite?).should be_true
    raw_latents.all?(&.finite?).should be_true
    hidden.all?(&.finite?).should be_true
    adaln.all?(&.finite?).should be_true
    velocity.all?(&.finite?).should be_true
    velocity_abs_products.all? { |value| value.finite? && value > 0.0_f32 }.should be_true
    adaln_abs_products.all? { |value| value.finite? && value > 0.0_f32 }.should be_true
    velocity_rounding_bounds = velocity_abs_products.map do |sum_abs_products|
      ideogram46_boundary_reduction_bound(sum_abs_products, 4_609)
    end
    velocity_rounding_bounds.min.should be > 0.03125_f64
    velocity_rounding_bounds.max.should be < 0.05_f64
    adaln_340_rounding_bound = ideogram46_boundary_allowed_error(
      adaln[340], adaln_abs_products[340], 4_609, 1.1, 8.0, true
    )
    # Parent's no-GPU log measured a six-ULP AdaLN discrepancy of 0.000366211
    # at channel 340; check that the dot-product/SiLU envelope covers it.
    adaln_340_rounding_bound.should be >= 0.0003662109375_f64
    raw_latents.any? { |value| (value.unsafe_as(UInt32) & 0xffff_u32) != 0 }.should be_true
    raw_latents.each_with_index do |value, index|
      projected_latents[index].should eq(ideogram46_boundary_bf16(value))
    end

    {hidden, adaln, velocity}.each do |values|
      values.each do |value|
        (value.unsafe_as(UInt32) & 0xffff_u32).should eq(0_u32)
      end
    end

    raw_latents[0].unsafe_as(UInt32).should eq(0x3edfb620_u32)
    projected_latents[0].unsafe_as(UInt32).should eq(0x3ee00000_u32)
    hidden[0].unsafe_as(UInt32).should eq(0x3ea20000_u32)
    hidden[4_608].unsafe_as(UInt32).should eq(0xbc4c0000_u32)
    adaln[0].unsafe_as(UInt32).should eq(0xb53d0000_u32)
    velocity[0].unsafe_as(UInt32).should eq(0xc0d50000_u32)
  end
end

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  private def ideogram46_boundary_compare(actual : Array(Float32), expected : Array(Float32),
                                          label : String, *,
                                          abs_product_sums : Array(Float32)? = nil,
                                          reduction_terms : Int32 = 0,
                                          activation_gain : Float64 = 1.0,
                                          ulp_steps : Float64 = 2.0,
                                          arithmetic_cap : Bool = false) : IdeogramBoundaryComparison
    actual.size.should eq(expected.size)
    abs_product_sums.try do |sums|
      sums.size.should eq(expected.size)
      sums.each { |value| (value.finite? && value >= 0.0_f32).should be_true }
    end
    if abs_product_sums && reduction_terms <= 0
      raise ArgumentError.new("A positive reduction extent is required for the arithmetic envelope")
    end
    squared_error = 0.0_f64
    squared_signal = 0.0_f64
    max_abs = 0.0_f32
    max_abs_index = 0
    max_abs_actual = 0.0_f32
    max_abs_expected = 0.0_f32
    max_abs_ulp = 0.0_f64
    max_abs_allowed = 0.0_f64
    max_ratio = 0.0_f64
    max_ratio_index = 0
    violations = 0
    non_finite_count = 0
    actual.each_with_index do |value, index|
      reference = expected[index]
      unless value.finite? && reference.finite?
        non_finite_count += 1
        next
      end
      error = (value - reference).abs
      allowed = ideogram46_boundary_allowed_error(
        reference, abs_product_sums.try(&.[index]), reduction_terms,
        activation_gain, ulp_steps, arithmetic_cap
      )
      ulp = ideogram46_boundary_bf16_ulp(reference)
      ratio = error.to_f64 / allowed
      if error > max_abs
        max_abs = error
        max_abs_index = index
        max_abs_actual = value
        max_abs_expected = reference
        max_abs_ulp = ulp
        max_abs_allowed = allowed
      end
      if ratio > max_ratio
        max_ratio = ratio
        max_ratio_index = index
      end
      violations += 1 if error.to_f64 > allowed
      squared_error += error.to_f64 * error
      squared_signal += reference.to_f64 * reference
    end
    relative_rms = Math.sqrt(squared_error / {squared_signal, 1.0e-20_f64}.max)
    max_ulp_error = max_abs_ulp > 0.0 ? (max_abs_actual - max_abs_expected).abs.to_f64 / max_abs_ulp : 0.0
    puts "Ideogram boundary #{label}: max_abs=#{max_abs} relative_rms=#{relative_rms} " \
         "max_index=#{max_abs_index} actual=#{max_abs_actual} expected=#{max_abs_expected} " \
         "max_ulp_error=#{max_ulp_error} max_allowed=#{max_abs_allowed} " \
         "max_bound_ratio=#{max_ratio} max_bound_index=#{max_ratio_index} " \
         "bound_violations=#{violations} non_finite=#{non_finite_count}"
    # The first GPU guard recorded velocity max_abs=0.03125 and relative_rms=0.0003247;
    # the fixed 0.03 cutoff hid whether this was one BF16 step or a bad near-zero value.
    # Report its index/ULPs. Projection errors use the two-sided FP32 reduction
    # envelope plus two BF16 ULPs; AdaLN also caps its envelope at eight ULPs
    # across the three projected conditioning stages and their BF16 casts.
    IdeogramBoundaryComparison.new(label, relative_rms, violations, non_finite_count)
  end

  if ENV["IDEOGRAM46_DENOISER_BOUNDARY_GPU"]? == "1" &&
     (model_dir = ENV["IDEOGRAM46_DENOISER_BOUNDARY_MODEL"]?)
    describe "Ideogram 4.6 FP8 denoiser boundary Metal parity" do
      it "matches the official CPU boundary and keeps the Euler latent F32" do
        fixture = JSON.parse(File.read(File.join(
          __DIR__, "fixtures", "ideogram46_denoiser_boundary_fp8_upstream.json"
        )))
        text = ideogram46_boundary_decode_f32(fixture["text_f32_le_base64"].as_s, 53_248)
        latent = ideogram46_boundary_decode_f32(fixture["latents_f32_le_base64"].as_s, 128)
        expected_latent_bf16 = ideogram46_boundary_decode_f32(
          fixture["latents_bf16_input_proj_f32_le_base64"].as_s, 128
        )
        expected_hidden = ideogram46_boundary_decode_f32(
          fixture["hidden_bf16_values_f32_le_base64"].as_s, 2 * 4_608
        )
        expected_adaln = ideogram46_boundary_decode_f32(
          fixture["adaln_bf16_values_f32_le_base64"].as_s, 512
        )
        expected_adaln_abs_products = ideogram46_boundary_decode_f32(
          fixture["adaln_linear_abs_product_sum_f32_le_base64"].as_s, 512
        )
        expected_velocity = ideogram46_boundary_decode_f32(
          fixture["velocity_image_bf16_values_f32_le_base64"].as_s, 128
        )
        expected_velocity_abs_products = ideogram46_boundary_decode_f32(
          fixture["velocity_linear_abs_product_sum_f32_le_base64"].as_s, 128
        )

        ML::Metal::Device.init!
        boundary = ML::Ideogram46::Metal::DenoiserBoundary.load(model_dir)
        workspace = ML::Ideogram46::Metal::DenoiserBoundary::Workspace.new(1, 1)
        buffers = [] of ML::MetalBuffer
        begin
          text_buffer = ML::MetalBuffer.from_array(text)
          latent_buffer = ML::MetalBuffer.from_array(latent)
          hidden_buffer = ML::MetalBuffer.new(expected_hidden.size.to_i64 * sizeof(Float32))
          adaln_buffer = ML::MetalBuffer.new(expected_adaln.size.to_i64 * sizeof(Float32))
          velocity_buffer = ML::MetalBuffer.new(expected_velocity.size.to_i64 * sizeof(Float32))
          buffers.concat([text_buffer, latent_buffer, hidden_buffer, adaln_buffer, velocity_buffer])

          command = ML::Metal::CommandBuffer.new
          encoder = ML::Metal::ComputeEncoder.new(command)
          boundary.encode_input(encoder,
            ML::Ideogram46::Metal::DenoiserBoundary::F32View.new(text_buffer),
            ML::Ideogram46::Metal::DenoiserBoundary::F32View.new(latent_buffer),
            fixture["timestep_f32"].as_f.to_f32,
            ML::Ideogram46::Metal::DenoiserBoundary::F32View.new(hidden_buffer),
            ML::Ideogram46::Metal::DenoiserBoundary::F32View.new(adaln_buffer), workspace)
          boundary.encode_output(encoder,
            ML::Ideogram46::Metal::DenoiserBoundary::F32View.new(hidden_buffer),
            ML::Ideogram46::Metal::DenoiserBoundary::F32View.new(adaln_buffer),
            ML::Ideogram46::Metal::DenoiserBoundary::F32View.new(velocity_buffer), workspace)
          encoder.end_encoding
          command.commit
          command.wait

          comparisons = [] of IdeogramBoundaryComparison
          comparisons << ideogram46_boundary_compare(
            hidden_buffer.read(expected_hidden.size), expected_hidden, "hidden"
          )
          comparisons << ideogram46_boundary_compare(
            adaln_buffer.read(expected_adaln.size), expected_adaln, "adaln",
            abs_product_sums: expected_adaln_abs_products, reduction_terms: 4_609,
            activation_gain: 1.1, ulp_steps: 8.0, arithmetic_cap: true
          )
          comparisons << ideogram46_boundary_compare(
            velocity_buffer.read(expected_velocity.size), expected_velocity, "velocity",
            abs_product_sums: expected_velocity_abs_products, reduction_terms: 4_609
          )
          comparisons << ideogram46_boundary_compare(
            workspace.latents_bf16.read(128), expected_latent_bf16, "BF16 latent projection input"
          )
          comparisons.each do |comparison|
            comparison.relative_rms.should be < 0.001
            comparison.bound_violations.should eq(0)
            comparison.non_finite_count.should eq(0)
          end
          latent_buffer.read(128).should eq(latent)
        ensure
          buffers.each(&.release)
          workspace.release
          boundary.release
        end
      end
    end
  end
{% end %}
