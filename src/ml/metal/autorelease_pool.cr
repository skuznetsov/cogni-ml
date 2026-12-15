{% if flag?(:darwin) && !flag?(:cpu_only) %}
  require "fiber/execution_context/isolated"

  lib MetalAutoreleasePoolFFI
    fun with_pool = gs_metal_with_autorelease_pool(callback : Void* ->, context : Void*) : Void
  end
{% end %}

module ML::Metal::AutoreleasePool
  {% if flag?(:darwin) && !flag?(:cpu_only) %}
    # Keep recurring worker jobs on one system thread and reuse their context.
    def self.on_isolated_thread(name : String, &operation : ->) : Nil
      if Fiber::ExecutionContext.current.is_a?(Fiber::ExecutionContext::Isolated)
        operation.call
      else
        Fiber::ExecutionContext::Isolated.new(name, &operation).wait
      end
    end

    def self.with_pool(&operation : ->) : Nil
      # A pool belongs to the OS thread. Crystal I/O can suspend a fiber and
      # resume it on a different thread in the default execution context.
      on_isolated_thread("metal-autorelease-pool") do
        failure = nil.as(Exception?)
        callback = -> do
          begin
            operation.call
          rescue ex
            failure = ex
          end
          nil
        end
        MetalAutoreleasePoolFFI.with_pool(
          ->(context : Void*) { Box(Proc(Nil)).unbox(context).call }, Box.box(callback),
        )
        failure.try { |error| raise error }
      end
    end
  {% else %}
    def self.on_isolated_thread(name : String, &) : Nil
      yield
    end

    def self.with_pool(&) : Nil
      yield
    end
  {% end %}
end
