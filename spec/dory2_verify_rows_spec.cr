require "spec"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "../src/ml/models/dory2/metal/predictions"
  require "../src/ml/metal/process_lease"

  private def expect_verify_row(actual : Array(Float32), expected : Array(Float32)) : Nil
    actual.size.should eq(expected.size)
    a = actual.to_unsafe.as(UInt32*)
    b = expected.to_unsafe.as(UInt32*)
    actual.each_with_index do |value, i|
      raise "Nonfinite Dory2 logit at #{i}" unless value.finite? && expected[i].finite?
      raise "Dory2 logit bits differ at #{i}" unless a[i] == b[i]
    end
  end

  describe ML::Dory2::Metal::PredictionSession do
    it "matches every scalar row and continuation for widths 2 through 8 across position 128" do
      path = ENV["DORY2_Q4_GGUF"]?
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_Q4_GGUF") unless path && ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      begin
        weights = ML::Dory2::Metal::Weights.new(path.not_nil!)
        begin
          weights.inspector.quantized?.should be_true
          serial = ML::Dory2::Metal::Session.new(weights, 2, 144)
          begin
            batch = ML::Dory2::Metal::PredictionSession.new(weights, 2, 144)
            begin
              # IDs from the published tokenizer fixtures. Start at position
              # 127 so even the two-row window crosses the split threshold.
              tokens = [22177, 1044, 4304, 1033, 3149, 1284, 4790, 3640, 1293, 1850]
              prompt = Array(Int32).new(127) { |i| tokens[i % tokens.size] }
              (2..8).each do |n|
                serial.reset
                batch.reset
                # Both sessions use ordinary prefill, with a small chunk to
                # keep the verifier's scratch allocation independent of n.
                initial = serial.append(prompt, 8)
                batch.append(prompt, 8).should eq(initial)
                expect_verify_row(batch.logits, serial.logits)
                ids = tokens.first(n)
                predictions = batch.append_predictions(ids)
                predictions.size.should eq(n)
                ids.each_with_index do |id, i|
                  next_id = serial.append([id])
                  predictions[i].should eq(next_id)
                  expect_verify_row(batch.prediction_logits(i), serial.logits)
                end
                batch.position.should eq(serial.position)
                expect_verify_row(batch.logits, serial.logits)
                following = serial.append([1032])
                batch.append([1032]).should eq(following)
                expect_verify_row(batch.logits, serial.logits)
                expect_raises(IndexError) { batch.prediction_logits(0) }
              end
            ensure
              batch.close
            end
          ensure
            serial.close
          end
        ensure
          weights.close
        end
      ensure
        lease.close
      end
    end
  end
{% end %}
