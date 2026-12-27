# Teacher-forced comparison of the native and mixed FFN-up kernels.
require "./g32_trial"
require "./teacher_comparison"

# Compare adjacent layouts with the same selection and two-loop graph.
layout = ARGV.shift if ARGV.first?.in?("--split", "--compact", "--five", "--table", "--u16", "--paired", "--wide", "--direct", "--stream", "--shift", "--mantissa", "--dense", "--routes", "--fold", "--prime", "--stripe", "--six", "--transition", "--palette")
modes = [] of String
if ARGV.size >= 3
  manifest = Dory2Reference::G32::Manifest.new(ARGV[1])
  teacher = File.open(ENV["DORY2_GGUF"]) { |file| Digest::SHA256.hexdigest(file) }
  abort "G32 teacher mismatch" unless teacher == manifest.model
  if layout
    abort "No selected G32 matrices" if manifest.selected.empty?
    case layout
    when "--six"        then modes.concat(%w(stripe six))
    when "--transition" then modes.concat(%w(six transition))
    when "--palette"    then modes.concat(%w(stripe palette))
    when "--stripe"     then modes.concat(%w(mantissa stripe))
    when "--prime"      then modes.concat(%w(dense prime))
    when "--fold"       then modes.concat(%w(dense fold))
    when "--routes"     then modes.concat(%w(dense routes))
    when "--dense"      then modes.concat(%w(mantissa dense))
    when "--mantissa"   then modes.concat(%w(stream mantissa))
    when "--shift"      then modes.concat(%w(stream shift))
    when "--stream"     then modes.concat(%w(wide stream))
    when "--direct"     then modes.concat(%w(wide direct))
    when "--wide"       then modes.concat(%w(paired wide))
    when "--paired"     then modes.concat(%w(u16 paired))
    when "--u16"        then modes.concat(%w(table u16))
    when "--table"      then modes.concat(%w(five table))
    when "--five"       then modes.concat(%w(compact five))
    when "--compact"    then modes.concat(%w(split compact))
    when "--split"      then modes.concat(%w(mixed split))
    end
  else
    modes.concat(%w(linear mixed)) unless manifest.selected.empty?
    modes.concat(%w(linear_all mixed_all))
  end
end

Dory2Reference::DownComparison.run(modes, verify_pair: layout.in?("--compact", "--five", "--table", "--u16", "--paired", "--wide", "--direct", "--stream", "--shift", "--mantissa", "--dense", "--routes", "--fold", "--prime", "--stripe", "--six", "--transition", "--palette")) do |weights, dir, mode|
  weights.install_trial(dir, mode)
end
