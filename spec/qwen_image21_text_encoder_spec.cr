require "./spec_helper"
require "../src/ml/models/qwen_image21/text_encoder"

private def qwen21_byte_tokenizer(single_image_prefix : Bool = false) : ML::GGUF::Qwen35Tokenizer
  specials = {
    151644 => "<|im_start|>",
    151645 => "<|im_end|>",
    151652 => "<|vision_start|>",
    151653 => "<|vision_end|>",
    151655 => "<|image_pad|>",
  }
  if single_image_prefix
    {
      "<|im_start|>system\n",
      "Comprehen",
      "d and an",
      "alyze the",
      " provided",
      " prompt.",
      "<|im_end|>\n",
    }.each_with_index { |piece, index| specials[151656 + index] = piece }
  end
  vocab = Array(String).new(specials.keys.max + 1, "")
  token_types = Array(Int32).new(vocab.size, 0)
  token_to_id = {} of String => Int32
  256.times do |byte|
    piece = ML::GGUF::Qwen35Tokenizer.gpt2_char_for(byte.to_u8).to_s
    vocab[byte] = piece
    token_to_id[piece] = byte.to_i32
  end
  specials.each do |id, piece|
    vocab[id] = piece
    token_types[id] = 3
    token_to_id[piece] = id.to_i32
  end
  # Keep the native encoder available without merging any byte pairs used by
  # the ASCII-only template assertions below.
  byte_zero = ML::GGUF::Qwen35Tokenizer.gpt2_char_for(0_u8).to_s
  byte_one = ML::GGUF::Qwen35Tokenizer.gpt2_char_for(1_u8).to_s
  ML::GGUF::Qwen35Tokenizer.new(
    vocab,
    eos_id: 151645,
    pad_id: 151643,
    add_bos: false,
    model_path: "synthetic-qwen-image21-tokenizer",
    token_to_id: token_to_id,
    bpe_ranks: { {byte_zero, byte_one} => 0 },
    token_types: token_types,
  )
end

describe ML::QwenImage21::TextEncoder do
  it "derives drop_idx from the complete system prefix including its trailing newline" do
    tokenizer = qwen21_byte_tokenizer
    prompt = "A lighthouse by a quiet harbor."
    input = ML::QwenImage21::TextEncoder.prepare_prompt(prompt, tokenizer)
    system_text = "<|im_start|>system\n#{ML::QwenImage21::TextEncoder::SYSTEM_PROMPT}<|im_end|>\n"

    input.raw_template_text.should eq(
      "#{system_text}<|im_start|>user\n#{prompt}<|im_end|>\n<|im_start|>assistant\n"
    )
    input.drop_idx.should eq(tokenizer.encode_native_only(system_text).size)
    input.raw_token_ids[0, input.drop_idx].should eq(tokenizer.encode_native_only(system_text))
    input.raw_token_ids[input.drop_idx].should eq(151644)
    input.retained_rows.first.should eq(input.drop_idx)
    input.retained_token_ids.first.should eq(151644)
    input.retained_rows.size.should eq(input.retained_token_ids.size)
  end

  it "uses the embedded native BPE even when the Qwen 3.5 bootstrap override is set" do
    old = ENV["QWEN35_NATIVE_TOKENIZER_OFF"]?
    ENV["QWEN35_NATIVE_TOKENIZER_OFF"] = "1"
    tokenizer = qwen21_byte_tokenizer
    input = ML::QwenImage21::TextEncoder.prepare_prompt("offline prompt", tokenizer)
    input.raw_token_ids[input.drop_idx].should eq(151644)
    input.retained_token_ids.should_not be_empty
  ensure
    if old
      ENV["QWEN35_NATIVE_TOKENIZER_OFF"] = old
    else
      ENV.delete("QWEN35_NATIVE_TOKENIZER_OFF")
    end
  end

  it "rejects an empty prompt" do
    tokenizer = qwen21_byte_tokenizer
    expect_raises(ArgumentError, "prompt must not be empty") do
      ML::QwenImage21::TextEncoder.prepare_prompt("", tokenizer)
    end
  end

  it "keeps two reference-image blocks ordered and gives each its own MRoPE grid" do
    tokenizer = qwen21_byte_tokenizer
    input = ML::QwenImage21::TextEncoder.prepare_multi_image_edit_prompt(
      "Use the donor texture.", tokenizer, [{32, 32}, {32, 32}],
    )
    image_rows = [] of Int32
    input.raw_token_ids.each_with_index do |token_id, index|
      image_rows << index if token_id == ML::QwenImage21::TextEncoder::IMAGE_TOKEN_ID
    end

    input.image_slots.should eq([256, 256])
    input.image_mask_raw.count(true).should eq(512)
    input.position_ids.size.should eq(input.raw_token_ids.size)
    first_image_row = image_rows[0]
    last_base_image_row = image_rows[255]
    first_donor_image_row = image_rows[256]
    input.position_ids[first_image_row].should eq({first_image_row, first_image_row, first_image_row})
    input.position_ids[image_rows[1]].should eq({first_image_row, first_image_row, first_image_row + 1})
    input.position_ids[last_base_image_row].should eq({first_image_row, first_image_row + 15, first_image_row + 15})
    first_run_end = last_base_image_row + 1
    expected_donor_start = first_image_row + 16 + (first_donor_image_row - first_run_end)
    input.position_ids[first_donor_image_row].should eq({expected_donor_start, expected_donor_start, expected_donor_start})
    input.position_ids[image_rows[256]][1].should eq(input.position_ids[image_rows[256]][0])
    input.position_ids[image_rows[256]][2].should eq(input.position_ids[image_rows[256]][0])
    input.position_ids[image_rows[511]][1].should eq(input.position_ids[image_rows[511]][0] + 15)
    input.position_ids[image_rows[511]][2].should eq(input.position_ids[image_rows[511]][0] + 15)
  end

  it "builds the exact no-donor image template and MRoPE positions" do
    tokenizer = qwen21_byte_tokenizer(true)
    encoder = ML::QwenImage21::TextEncoder
    prompt = "Keep the background unchanged."
    input = encoder.prepare_single_image_edit_prompt(prompt, tokenizer, 32, 48)
    slots = 16 * 24
    system_text = "<|im_start|>system\n#{ML::QwenImage21::TextEncoder::SYSTEM_PROMPT}<|im_end|>\n"
    image_block = "<image1><|vision_start|>#{"<|image_pad|>" * slots}<|vision_end|>"
    template = "#{system_text}<|im_start|>user\n#{image_block}#{prompt}<|im_end|>\n<|im_start|>assistant\n"

    input.raw_token_ids.should eq(tokenizer.encode_native_only(template.unicode_normalize(:nfc)))
    input.image_slots.should eq([slots])
    input.image_mask_raw.count(true).should eq(slots)
    input.raw_token_ids.index(ML::QwenImage21::TextEncoder::IMAGE_TOKEN_ID).should eq(22)
    input.position_ids[22].should eq({22, 22, 22})
    input.position_ids[22 + slots - 1].should eq({22, 37, 45})

    empty_prompt = encoder.prepare_single_image_edit_prompt("", tokenizer, 32, 48)
    one_space_prompt = encoder.prepare_single_image_edit_prompt(" ", tokenizer, 32, 48)
    empty_prompt.raw_token_ids.should eq(one_space_prompt.raw_token_ids)
    empty_prompt.position_ids.should eq(one_space_prompt.position_ids)
  end

  it "keeps a base image and two donor blocks ordered with independent MRoPE grids" do
    tokenizer = qwen21_byte_tokenizer
    input = ML::QwenImage21::TextEncoder.prepare_multi_image_edit_prompt(
      "Use the first donor's subject and the second donor's style.", tokenizer,
      [{16, 32}, {32, 16}, {32, 32}],
    )
    image_rows = [] of Int32
    input.raw_token_ids.each_with_index do |token_id, index|
      image_rows << index if token_id == ML::QwenImage21::TextEncoder::IMAGE_TOKEN_ID
    end

    input.image_slots.should eq([128, 128, 256])
    image_rows.size.should eq(512)
    input.image_mask_raw.count(true).should eq(512)
    first_start = image_rows[0]
    second_start = first_start + 16 + (image_rows[128] - (first_start + 128))
    third_start = second_start + 16 + (image_rows[256] - (image_rows[128] + 128))
    input.position_ids[first_start].should eq({first_start, first_start, first_start})
    input.position_ids[image_rows[127]].should eq({first_start, first_start + 7, first_start + 15})
    input.position_ids[image_rows[128]].should eq({second_start, second_start, second_start})
    input.position_ids[image_rows[255]].should eq({second_start, second_start + 15, second_start + 7})
    input.position_ids[image_rows[256]].should eq({third_start, third_start, third_start})
    input.position_ids[image_rows[511]].should eq({third_start, third_start + 15, third_start + 15})
  end

  it "fits three prepared 512-square images and a short prompt inside 1024 rows" do
    tokenizer = qwen21_byte_tokenizer
    input = ML::QwenImage21::TextEncoder.prepare_multi_image_edit_prompt(
      "Use both references.", tokenizer, [{32, 32}, {32, 32}, {32, 32}],
    )

    input.image_slots.should eq([256, 256, 256])
    input.image_mask_raw.count(true).should eq(768)
    input.retained_count.should be <= 1024
  end

  it "rejects a fourth condition image before text model loading" do
    tokenizer = qwen21_byte_tokenizer
    expect_raises(ArgumentError, /two or three condition images/) do
      ML::QwenImage21::TextEncoder.prepare_multi_image_edit_prompt(
        "Use the references.", tokenizer, [{32, 32}, {32, 32}, {32, 32}, {32, 32}],
      )
    end
  end

  it "keeps 4K and 8K actual encoder rows without clipping text or image runs" do
    tokenizer = qwen21_byte_tokenizer
    encoder = ML::QwenImage21::TextEncoder
    text_overhead = encoder.prepare_prompt("x", tokenizer).retained_rows.size - 1
    text = encoder.prepare_prompt("x " * ((8192 - text_overhead) // 2) + "x" * ((8192 - text_overhead) % 2), tokenizer)
    text.retained_rows.size.should eq(8192)
    text.retained_rows.last.should eq(text.raw_token_ids.size - 1)

    grids = [{32, 32}, {32, 32}, {32, 32}]
    edit_overhead = encoder.prepare_multi_image_edit_prompt("x", tokenizer, grids).retained_count - 1
    words = 4096 - edit_overhead
    edit = encoder.prepare_multi_image_edit_prompt("x " * (words // 2) + "x" * (words % 2), tokenizer, grids)
    edit.retained_count.should eq(4096)
    edit.image_slots.should eq([256, 256, 256])
    edit.image_mask_raw.count(true).should eq(768)
    edit.position_ids.size.should eq(edit.raw_token_ids.size)
  end
end

describe ML::QwenImage21::ContextCapacity do
  it "separates actual encoder rows from the expanded DiT prefix" do
    capacity = ML::QwenImage21::ContextCapacity
    capacity.prefix_rows(4096, 768).should eq(6400)
    capacity.prefix_rows(8192, 0).should eq(8192)
    gib = 1_i64 << 30
    bytes = capacity.denoiser_bytes(8192, 0, 1024, 4096, 12288, 32, 5_i64 * gib)
    bytes.should be > 14_i64 * gib
    bytes.should be < 22_i64 * gib
    capacity.denoiser_bytes(8192, 768, 1024, 4096, 12288, 32, 5_i64 * gib).should be > bytes
    capacity.encoder_bytes(8203, 0).should be > 8_i64 * gib
  end

  it "reserves unified memory and honors the smaller live Metal budget" do
    capacity = ML::QwenImage21::ContextCapacity
    gib = 1_i64 << 30
    capacity.available_bytes(64_i64 * gib, 30_i64 * gib).should eq(30_i64 * gib - (64_i64 * gib // 10))
    capacity.available_bytes(64_i64 * gib, 30_i64 * gib, 10_i64 * gib).should eq(10_i64 * gib)
    capacity.available_bytes(64_i64 * gib, gib).should eq(0)
    capacity.available_bytes(0_i64, 64_i64 * gib).should eq(0)
  end

  it "rejects paired activation extents beyond the native indexing limit" do
    expect_raises(ML::QwenImage21::ContextCapacity::Error, /paired denoiser.*activation indexing/) do
      ML::QwenImage21::ContextCapacity.check_denoiser_batch2!({64, 80}, 16_000, 4096, 12_288, 32, 1_i64 << 30)
    end
  end

  it "enforces raw positions and the on-disk representation separately" do
    capacity = ML::QwenImage21::ContextCapacity
    max_rows = ML::GGUF::QwenImage21ConditioningBundle::MAX_ENCODER_ROWS
    capacity.validate_encoder_rows!(8192 + 12, 8192)
    expect_raises(ArgumentError, /raw positions/) do
      capacity.validate_encoder_rows!(ML::QwenImage21::ContextCapacity::MAX_RAW_POSITIONS + 1, 8192)
    end
    expect_raises(ArgumentError, /bundle size/) do
      capacity.validate_encoder_rows!(max_rows + 12, max_rows + 1)
    end
    expect_raises(ArgumentError, /activation indexing/) do
      capacity.validate_encoder_rows!(43_691, 16_384)
    end
  end
end
