require "spec"
require "../src/ml/metal/autorelease_pool"

{% if flag?(:darwin) && !flag?(:cpu_only) %}
  describe ML::Metal::AutoreleasePool do
    it "keeps consecutive pools on the worker thread across suspensions" do
      caller = Thread.current
      ML::Metal::AutoreleasePool.on_isolated_thread("metal-autorelease-pool-spec") do
        worker = Thread.current
        worker.should_not be(caller)
        2.times do
          ML::Metal::AutoreleasePool.with_pool do
            Thread.current.should be(worker)
            sleep 1.millisecond
            Thread.current.should be(worker)
          end
          Thread.current.should be(worker)
        end
      end
    end

    it "propagates a throwing callback after draining the pool" do
      expect_raises(ArgumentError, "pool callback failed") do
        ML::Metal::AutoreleasePool.with_pool do
          Fiber::ExecutionContext.current.should be_a(Fiber::ExecutionContext::Isolated)
          raise ArgumentError.new("pool callback failed")
        end
      end
    end
  end
{% end %}
