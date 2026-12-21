require "option_parser"
require "./support/hy_nomas_generation"

# Decode a reference-plus-sample latent timeline with the pinned native PixelUMM
# plans. Inputs and output are little-endian contiguous F32, with NCTHW pixels.
module HyBoxI2VDecode
  extend self

  BUNDLE     = "/opt/mldata_ssd/models/hy-nomas/pixelumm-ft-bac719a8/weights"
  CACHE      = "#{BUNDLE}/pixelumm-thirty-six-bf16-cache.json"
  CACHE_SHA  = "7cbf6d8a3587f0cd23e07120a9ad1a222b4ffadfa4c1c840609c425d16e3476d"
  CONFIG     = ML::Video::PixelUMMGeneration::Config.new(total_latent_frames: 35)
  ROPE_BYTES = CONFIG.token_count.to_i64 * 128 * sizeof(Float32)

  def check_input(path : String, bytes : Int64) : Nil
    raise ArgumentError.new("Expected regular input file: #{path}") unless File.file?(path)
    raise ArgumentError.new("Incorrect size for #{path}: expected #{bytes}") unless File.size(path) == bytes
  end

  def load_input(arena : ML::Video::Arena, name : String, path : String, bytes : Int64) : ML::MetalBuffer
    buffer = arena.alloc(name, (bytes // sizeof(Float32)).to_i32)
    File.open(path) do |file|
      file.read_fully(Bytes.new(buffer.contents.as(UInt8*), bytes.to_i32))
    end
    buffer
  end

  def run(latent_path : String, noise_path : String, cos_path : String, sin_path : String, output : String, validate_only : Bool) : Nil
    check_input(latent_path, CONFIG.latent_elements * sizeof(Float32))
    check_input(noise_path, CONFIG.output_elements * sizeof(Float32))
    check_input(cos_path, ROPE_BYTES)
    check_input(sin_path, ROPE_BYTES)
    raise ArgumentError.new("Output already exists: #{output}") if File.exists?(output)
    raise ArgumentError.new("Output directory does not exist") unless Dir.exists?(File.dirname(output))
    if validate_only
      puts "Inputs valid: 35 latent frames, 6 windows, 140 RGB frames"
      return
    end

    cache = HyNomasGeneration::TensorFile.new(File.realpath(CACHE), CACHE_SHA, 16_i64 * HyNomasGeneration::GIB)
    doc = cache.document
    unless doc["schema"].as_s == "cogni_ml.pixelumm_bf16_weight_cache/v1" &&
           doc["upstream_revision"].as_s == PixelUMMBlockProbe::UPSTREAM_REVISION &&
           doc["runtime_dtype"].as_s == "BF16"
      raise ArgumentError.new("PixelUMM cache lineage mismatch")
    end
    weights = cache.records("weights")
    PixelUMMTwoBlockProbe.validate_weights!(weights, 36)
    cache.validate_ranges!(weights.values, contiguous: true)
    cache.verify_payload!
    stem_file = HyNomasGeneration.authenticate_f32("#{BUNDLE}/stem-f32.safetensors", HyNomasGeneration::STEM_SHA)
    head_file = HyNomasGeneration.authenticate_f32("#{BUNDLE}/head-f32.safetensors", HyNomasGeneration::HEAD_SHA)
    budget = 32_i64 * HyNomasGeneration::GIB
    stem_plan = ML::Video::WeightPlan.new([stem_file], HyNomasGeneration.stem_bindings, budget, require_all: true)
    head_plan = ML::Video::WeightPlan.new([head_file], HyNomasGeneration.head_bindings, budget,
      resident_dtype: ML::Video::WeightDType::BF16, require_all: true, allow_f32_to_bf16: true)

    inputs = ML::Video::Arena.new
    weight_arena = ML::Video::Arena.new
    stem_arena = ML::Video::Arena.new
    head_arena = ML::Video::Arena.new
    latent = load_input(inputs, "latent", latent_path, CONFIG.latent_elements * sizeof(Float32))
    noise = load_input(inputs, "noise", noise_path, CONFIG.output_elements * sizeof(Float32))
    cos = load_input(inputs, "cos", cos_path, ROPE_BYTES)
    sin = load_input(inputs, "sin", sin_path, ROPE_BYTES)
    stem_prepared = ML::Video::PreparedWeights.new(stem_plan, stem_arena)
    head_prepared = ML::Video::PreparedWeights.new(head_plan, head_arena)
    stem = ML::Video::PixelUMMGeneration::StemPlan.new(CONFIG, latent: latent, noise: noise,
      weights: ML::Video::PixelUMMGeneration::StemWeights.new(
        embed_weight: stem_arena["embed.weight"], embed_bias: stem_arena["embed.bias"],
        cond_weight: stem_arena["cond_proj.weight"], cond_bias: stem_arena["cond_proj.bias"]))
    assembly = ML::Video::PixelUMMGeneration::AssemblyPlan.new(CONFIG)
    config = CONFIG.decoder_config
    captures = Array(Array(String)).new(36) { [] of String }
    workspace_bytes = ML::Video::PixelUMMDecoderBlockMPS::Workspace.owned_bytes(config, config.layout, captures, reuse_outputs: true)
    workspace = ML::Video::PixelUMMDecoderBlockMPS::Workspace.new(config,
      captures_by_slot: captures, max_owned_bytes: workspace_bytes,
      reuse_outputs: true, max_passes_per_chain: CONFIG.window_count)
    blocks = [] of ML::Video::PixelUMMDecoderBlockMPS::Plan
    input = stem.output_bf16
    36.times do |slot|
      HyNomasGeneration.emit("decoder_load_block", block: slot)
      block_weights = {} of String => ML::MetalBuffer
      PixelUMMBlockProbe.weight_shapes.each do |name, _|
        full_name = "block#{slot}.#{name}"
        record = weights[full_name]
        buffer = weight_arena.alloc_weight(full_name, (record.nbytes // 2).to_i32, ML::Video::WeightDType::BF16)
        cache.upload_into!(record, buffer)
        block_weights[name] = buffer
      end
      block = ML::Video::PixelUMMDecoderBlockMPS::Plan.new(config, input: input, weights: block_weights,
        cos: cos, sin: sin, max_named_bytes: workspace_bytes, captures: [] of String,
        workspace: workspace, slot: slot, ffn_f32: true)
      blocks << block
      input = block.output
    end
    hc = ML::Video::PixelUMMDecoderHeadMPS::Config.new(temporal: config.temporal, height: config.height, width: config.width)
    head = ML::Video::PixelUMMDecoderHeadMPS::Plan.new(hc, input: input, weights: head_arena.buffers.dup,
      max_named_bytes: ML::Video::PixelUMMDecoderHeadMPS::Plan.owned_bytes(hc),
      max_passes_per_chain: CONFIG.window_count)
    chain = ML::Metal::MPSCommandChain.new
    stem_prepared.encode(chain.encoder)
    head_prepared.encode(chain.encoder)
    CONFIG.window_starts.each do |start|
      stem.encode(chain, start)
      blocks.each(&.encode(chain))
      head.encode(chain)
      assembly.encode_merge(chain, window_bf16: head.output, start_latent_frame: start)
      HyNomasGeneration.emit("decoder_window_encoded", start_latent_frame: start)
    end
    assembly.encode_finalize(chain)
    chain.commit_and_wait
    raise "Decoder command failed" unless chain.completed?
    HyNomasGeneration.write_fresh_output(output) do |file|
      file.write(Bytes.new(assembly.output_f32.contents.as(UInt8*), assembly.output_f32.size.to_i32))
    end
    HyNomasGeneration.emit("decoder_written", output: output)
    head.release
    blocks.reverse_each(&.release)
    workspace.release
    assembly.release
    stem.release
    head_prepared.release
    stem_prepared.release
    weight_arena.release
    head_arena.release
    stem_arena.release
    inputs.release
    stem_file.close
    head_file.close
  end
end

latent = noise = cos = sin = output = ""
validate_only = false
OptionParser.parse do |parser|
  parser.banner = "Usage: hy_box_i2v_decode --latent FILE --noise FILE --cos FILE --sin FILE --output FILE [--validate-only]"
  parser.on("--latent FILE", "F32 NCTHW [1,32,35,9,16]") { |value| latent = value }
  parser.on("--noise FILE", "F32 NCTHW [1,3,140,288,512]") { |value| noise = value }
  parser.on("--cos FILE", "F32 tile-major RoPE cosine") { |value| cos = value }
  parser.on("--sin FILE", "F32 tile-major RoPE sine") { |value| sin = value }
  parser.on("--output FILE", "Fresh F32 NCTHW RGB [1,3,140,288,512] in [0,1]") { |value| output = value }
  parser.on("--validate-only", "Check input sizes without Metal") { validate_only = true }
  parser.on("-h", "--help", "Show help") { puts parser; exit }
end
abort "All five file arguments are required" if {latent, noise, cos, sin, output}.any?(&.empty?)
HyBoxI2VDecode.run(latent, noise, cos, sin, output, validate_only)
