# Isolated two-pass GDP V scoring against BF16 teacher continuations.
require "./g32_trial"
{% if flag?(:v_trial) %}
  require "./gdp_v_trial"
{% end %}

private alias M = ML::Dory2::Metal
private alias AQ = Dory2Reference::ActivationQuant

private LOGITS    = 131072
private ROW_BYTES = 4_i64 + LOGITS.to_i64 * 4
private END_IDS   = {2, 11}

module ML::Dory2::Metal
  class Weights
    @screen_visits = {} of String => Int64
    @screen_expected = {} of String => Int32

    # Check every GDP projection in the two-loop layout, including the Q6
    # matrices left unchanged by an overlay. The loader authenticates payloads.
    def screen_prepare!(selected : Array(Int32)) : Nil
      layout = @inspector.config.layout(2, CacheMode::PerLoop)
      layers = layout.layers.select(&.kind.gdp?)
      ids = layers.map(&.physical).uniq.sort
      eligible = ids & Inspector::Q6_K_ATTN_V
      eligible_visits = layers.count { |layer| eligible.includes?(layer.physical) }
      unless eligible.size == 13 && eligible_visits == 17 && selected.uniq == selected && (selected - eligible).empty?
        raise "Unexpected GDP V physical layout or selection"
      end
      layers.each do |layer|
        prefix = "blk.#{layer.physical}."
        @screen_expected[prefix] = layers.count { |l| l.physical == layer.physical }
        @screen_visits[prefix] = 0_i64
      end
      ids.each do |id|
        tensor = @inspector.tensor("blk.#{id}.attn_v.weight")
        valid = if @inspector.quantized?
                  eligible.includes?(id) && !selected.includes?(id) ? tensor.type.q6_k? : tensor.type.q4_k?
                else
                  selected.empty? && tensor.type.bf16?
                end
        raise "Unexpected GDP V type or shape for #{id}" unless valid && tensor.dims == [3072_i64, 9216_i64]
      end
      STDERR.puts "gdp_v_q4=#{selected.sort.join(",")} gdp_v_q6=#{@inspector.quantized? ? (eligible - selected).join(",") : "none"} visits=#{layers.size} eligible_visits=#{eligible_visits}"
    end

    def screen_check!(tokens : Int32) : Nil
      raise "GDP V screen was not prepared" if @screen_expected.empty?
      @screen_visits.each do |prefix, count|
        expected = @screen_expected[prefix].to_i64 * tokens
        raise "GDP V visit mismatch #{prefix}: #{count} vs #{expected}" unless count == expected
        @screen_visits[prefix] = 0_i64
      end
    end

    def screen_visit(prefix : String, rows : Int32) : Nil
      @screen_visits[prefix] += rows
    end
  end

  struct Ops
    def gdp_projections(prefix : String, input : Rows, mixed : Rows, z : Rows, alpha : Rows, beta : Rows) : Nil
      @weights.screen_visit(prefix, input.count)
      previous_def
    end
  end
end

private record Prompt, path : String, name : String, ids : Array(Int32), digest : String

private def read_prompt(path : String, rows : Int32) : Prompt
  text = File.read(path).strip
  raise "Empty prompt #{path}" if text.empty?
  ids = text.split(/[\s,]+/).map(&.to_i)
  unless ids.size.in?(1..448) && ids.size + rows - 1 <= 512 && ids.all?(&.in?(0...LOGITS))
    raise "Invalid prompt or context overflow: #{path}"
  end
  Prompt.new(path, File.basename(path), ids, Digest::SHA256.hexdigest(ids.to_json))
end

# Check the identity and size before constructing the Metal owner.
private def check_reference(path : String, prompt : Prompt, rows : Int32) : Nil
  File.open(path, "rb") do |file|
    raise "Wrong prompt for #{path}" unless file.gets == prompt.digest
    bytes = file.size - file.pos
    unless bytes > 0 && bytes % ROW_BYTES == 0 && (bytes // ROW_BYTES).in?(1..rows)
      raise "Invalid reference length for #{path}"
    end
  end
end

abort "Usage: gdp_v_screen bf16 REFDIR ROWS PROMPT... | base REFDIR ROWS PROMPT... | six REFDIR ROWS SIX_DIR PROMPT... | variant REFDIR ROWS SIX_DIR OVERLAY PROMPT..." if ARGV.size < 4
mode, refs, row_arg = ARGV.shift(3)
raise "Unknown mode" unless mode.in?("bf16", "base", "six", "variant")
rows = row_arg.to_i
raise "Expected 1..64 rows" unless rows.in?(1..64)
six = ARGV.shift if mode.in?("six", "variant")
overlay = ARGV.shift if mode == "variant"
raise "Missing arguments" if (mode.in?("six", "variant") && !six) || (mode == "variant" && !overlay) || ARGV.empty?
prompts = ARGV.map { |path| read_prompt(path, rows) }
raise "Duplicate prompt names" unless prompts.map(&.name).uniq.size == prompts.size
if mode == "bf16"
  Dir.mkdir_p(refs)
  prompts.each do |prompt|
    dest = File.join(refs, prompt.name + ".bfrows")
    raise "Reference already exists: #{dest}" if File.exists?(dest)
  end
else
  prompts.each { |prompt| check_reference(File.join(refs, prompt.name + ".bfrows"), prompt, rows) }
end

# Optional calibration output uses the same prompt digest and row format as
# BF16. Always feed the teacher token, even when the candidate disagrees.
{% if flag?(:dory2_head_calibration) %}
  capture_dir = ENV["DORY2_HEAD_CALIBRATION"]?
  if capture_dir
    raise "Head calibration requires six mode" unless mode == "six"
    Dir.mkdir(capture_dir)
  end
{% end %}

selected = [] of Int32
{% if flag?(:v_trial) %}
  if overlay
    manifest = Dory2Reference::GDPVTrial::Manifest.new(overlay)
    selected = manifest.tensors.map(&.physical_id)
  end
{% else %}
  raise "Variant requires -Dv_trial" if overlay
{% end %}

lease = ML::Metal::ProcessLease.acquire
begin
  weights = M::Weights.new(ENV[mode == "bf16" ? "DORY2_GGUF" : "DORY2_Q4_GGUF"])
  begin
    weights.install_trial(six.not_nil!, "six") if six
    {% if flag?(:v_trial) %}
      weights.install_gdp_v_trial(overlay.not_nil!) if overlay
    {% end %}
    weights.screen_prepare!(selected)
    session = M::Session.new(weights, 2, 512)
    begin
      prompts.each do |prompt|
        session.reset
        dest = File.join(refs, prompt.name + ".bfrows")
        if mode == "bf16"
          temp = dest + ".tmp-#{Process.pid}"
          begin
            count = 0
            token = 0
            File.open(temp, "wb") do |file|
              file.puts prompt.digest
              rows.times do |row|
                token = session.append(row == 0 ? prompt.ids : [token])
                logits = session.logits
                unless logits.size == LOGITS && logits.all?(&.finite?) && token.in?(0...LOGITS) && logits[token] == logits.max
                  raise "Invalid teacher logits for #{prompt.name} row #{row}"
                end
                file.write_bytes(token)
                file.write(Slice.new(logits.to_unsafe, logits.size).to_unsafe_bytes)
                count += 1
                break if END_IDS.includes?(token)
              end
            end
            raise "Unexpected teacher position" unless session.position == prompt.ids.size + count - 1
            weights.screen_check!(session.position)
            File.rename(temp, dest)
            puts "teacher=#{prompt.name} rows=#{count} sha256=#{File.open(dest) { |f| Digest::SHA256.hexdigest(f) }}"
          ensure
            File.delete(temp) if File.exists?(temp)
          end
        else
          {% if flag?(:dory2_head_calibration) %}
            capture = IO::Memory.new if capture_dir
            capture.try &.puts(prompt.digest)
          {% end %}
          score = AQ::Comparison.new
          token = 0
          File.open(dest, "rb") do |file|
            raise "Wrong prompt for #{dest}" unless file.gets == prompt.digest
            reference = Array(Float32).new(LOGITS, 0_f32)
            count = ((file.size - file.pos) // ROW_BYTES).to_i32
            count.times do |row|
              prediction = session.append(row == 0 ? prompt.ids : [token])
              logits = session.logits
              token = file.read_bytes(Int32)
              file.read_fully(Slice.new(reference.to_unsafe, reference.size).to_unsafe_bytes)
              raise "Invalid candidate vocabulary" unless logits.size == LOGITS
              score.add(reference, token, logits, prediction)
              {% if flag?(:dory2_head_calibration) %}
                if capture
                  capture.write_bytes(prediction)
                  capture.write(Slice.new(logits.to_unsafe, logits.size).to_unsafe_bytes)
                end
              {% end %}
              if END_IDS.includes?(token)
                raise "Data after teacher EOS" unless row == count - 1
              elsif row == count - 1 && count < rows
                raise "Reference ended before EOS or requested rows"
              end
            end
            raise "Unexpected reference data" if file.read_byte
          end
          raise "Unexpected candidate position" unless session.position == prompt.ids.size + score.rows - 1
          weights.check_visits!(session.position, prompt.ids.size)
          weights.screen_check!(session.position)
          {% if flag?(:dory2_head_calibration) %}
            if capture && capture_dir
              File.write(File.join(capture_dir, prompt.name + ".bfrows"), capture.to_slice)
            end
          {% end %}
          puts "mode=#{mode} prompt=#{prompt.name} rows=#{score.rows} retained=#{score.retained} mean_kl=#{score.mean_kl} rms=#{score.rms}"
        end
        STDOUT.flush
      end
    ensure
      session.close
    end
  ensure
    weights.close
  end
ensure
  lease.close
end
