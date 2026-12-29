# Materialize a panel for gdp_v_screen. Keep the same non-thinking chat
# template for the teacher, calibration heads and evaluation candidates.
require "../../src/ml/models/dory2/tokenizer"
require "json"
require "set"

abort "Usage: head_prompts PANEL.json NEW_IDS_DIR" unless ARGV.size == 2
source, dest = ARGV
parser = JSON::PullParser.new(File.read(source))
prompts = {} of String => String
parser.read_object do |name|
  raise "Duplicate prompt name" if prompts.has_key?(name)
  prompts[name] = parser.read_string
end
raise "Empty prompt panel" if prompts.empty?
raise "Output directory already exists" if File.exists?(dest)
file = ML::GGUF::GGUFFile.new(ENV["DORY2_Q4_GGUF"], mmap_tensors: true)
begin
  codec = ML::Dory2::Tokenizer.new(file)
  seen = Set(Array(Int32)).new
  panel = prompts.map do |name, prompt|
    # The screen writes a temporary BF16 capture under the same basename.
    raise "Invalid prompt name" if name.bytesize + ".ids.bfrows.tmp-2147483647".bytesize > 255
    raise "Invalid prompt name" unless name.matches?(/\A[a-z][a-z0-9_]*\z/)
    raise "Empty prompt: #{name}" if prompt.blank?
    text = ML::Dory2::Tokenizer.chat([{"user", prompt}], false)
    ids = codec.encode(text)
    raise "Prompt outside screen limits: #{name}" unless ids.size.in?(1..448) && ids.all?(&.in?(0...131072))
    raise "Tokenizer mismatch: #{name}" unless codec.decode(ids) == text
    raise "Duplicate tokenized prompt: #{name}" unless seen.add?(ids)
    {name, ids}
  end
  Dir.mkdir(dest)
  panel.each do |name, ids|
    File.write(File.join(dest, "#{name}.ids"), ids.join(","))
    puts "#{name} #{ids.size} tokens"
  end
ensure
  file.close
end
