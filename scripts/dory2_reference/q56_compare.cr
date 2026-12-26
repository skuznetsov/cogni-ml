require "./q56_trial"
require "./compare_down"

Dory2Reference::DownComparison.run(%w(q5 mix24 mix4 mix12 mix36)) do |weights, dir, mode|
  weights.install_trial(dir, mode)
end
