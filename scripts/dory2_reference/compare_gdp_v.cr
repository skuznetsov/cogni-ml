# Compare the same physical selection before and after offline compensation.
require "./g32_trial"
require "./gdp_v_trial"
require "./teacher_comparison"

abort "Usage: compare_gdp_v PLAIN_DIR FIT_DIR ROWS SIX_DIR PROMPT.ids [PROMPT.ids ...]" if ARGV.size < 5
plain, fit = ARGV.shift(2)
original, fitted = {plain, fit}.map { |dir| Dory2Reference::GDPVTrial::Manifest.new(dir) }
unless original.visits == fitted.visits
  abort "Plain and fitted GDP V must select the same physical matrices and visits"
end

Dory2Reference::DownComparison.run(%w(six plain fit)) do |weights, dir, mode|
  weights.install_trial(dir, "six")
  weights.install_gdp_v_trial(mode == "plain" ? plain : fit) unless mode == "six"
end
