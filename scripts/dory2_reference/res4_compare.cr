require "./res4_trial"
require "./compare_down"

Dory2Reference::DownComparison.run(%w(q4 hybrid)) do |weights, dir, mode|
  weights.install_trial(dir, mode == "hybrid")
end
