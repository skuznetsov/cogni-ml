# Teacher-forced comparison of the native and mixed FFN-up kernels.
require "./g32_trial"
require "./teacher_comparison"

modes = [] of String
if ARGV.size >= 3
  manifest = Dory2Reference::G32::Manifest.new(ARGV[1])
  teacher = File.open(ENV["DORY2_GGUF"]) { |file| Digest::SHA256.hexdigest(file) }
  abort "G32 teacher mismatch" unless teacher == manifest.model
  modes.concat(%w(linear mixed)) unless manifest.selected.empty?
  modes.concat(%w(linear_all mixed_all))
end

Dory2Reference::DownComparison.run(modes) do |weights, dir, mode|
  weights.install_trial(dir, mode)
end
