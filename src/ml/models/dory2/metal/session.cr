require "./ops"

module ML::Dory2::Metal
  # One request per session. Shared weights must outlive the session.
  class Session
    MAX_CONTEXT     = Config::CONTEXT_4B
    MAX_CHUNK       = Rows::MAX_COUNT
    REFERENCE_CHUNK =  256
    private REFERENCE_LIMIT = 1024
    private alias Argmax = ML::GGUF::Qwen4::Metal::StrictArgmax
    private alias ArgmaxView = ML::GGUF::Qwen4::Metal::ExpertProjection::View
    private record Modulation, gamma : View, beta : View, gate : View, adapter : View
    private record Entry, gamma : View, beta : View, mix : View, exit_gate : View
    private enum OutputRows
      None
      Last
      All
    end

    getter default_chunk : Int32
    getter position = 0
    getter layout : Layout
    getter context : Int32
    getter gpu_seconds = 0.0
    getter? closed = false
    @poisoned = false
    @trace_valid = false
    @buffers = [] of ML::MetalBuffer
    @kv = [] of View
    @gdp = [] of GDPBlock
    @prior_gdp : Array(GDPBlock)? = nil
    @mods = {} of Int32 => Modulation
    @entries = [] of Entry
    @scratch = {} of Symbol => View
    @scratch_rows = 0
    @trace = {} of String => View
    @argmax : Argmax? = nil

    def initialize(@weights : Weights, loops : Int32 = 2, @context : Int32 = 4096, *, @strict_prefill : Bool = false, @trace_projection_inputs : Bool = false)
      @layout = @weights.inspector.config.layout(loops, CacheMode::PerLoop)
      raise ArgumentError.new("Dory2 context must be in 1..#{MAX_CONTEXT}") unless @context.in?(1..MAX_CONTEXT)
      @default_chunk = !@strict_prefill && @weights.inspector.quantized? ? MAX_CHUNK : REFERENCE_CHUNK
      @weights.acquire_session
      begin
        @argmax = Argmax.new(131072)
        # At 256K each slot occupies 1 GiB. Check the aggregate in 64 bits
        # before allocating any of the per-loop cache buffers.
        slot_bytes = @context.to_i64 * Ops::KV_BYTES_PER_TOKEN
        device = ML::Metal::Device.instance
        if slot_bytes * @layout.kv_slots > device.recommended_working_set_size - device.current_allocated_size
          raise IO::Error.new("Insufficient Metal working set for Dory2 KV cache")
        end
        @layout.kv_slots.times { @kv << allocate((slot_bytes // sizeof(Float32)).to_i32) }
        @layout.state_slots.times { @gdp << GDPBlock.new(fused: true) }
        # Eight rows also cover split attention and speculative verification.
        reserve_rows(8)
        @scratch[:logits] = View.new(ML::MetalBuffer.new(131072_i64 * 4))
        command { |op| prepare(op) }
      rescue ex
        close
        raise ex
      end
    end

    def close : Nil
      return if @closed
      @closed = true
      @argmax.try &.close
      @gdp.each(&.close)
      @scratch.each_value { |view| view.buffer.release }
      @scratch.clear
      @buffers.each(&.release)
      @buffers.clear
      @weights.release_session
    end

    def reset : Nil
      raise IO::Error.new("Closed Dory2 session") if @closed
      @poisoned = true
      command { |op| @gdp.each { |block| block.reset(op.encoder) } }
      # No KV position is visible until it has been overwritten.
      @position = 0
      @trace_valid = false
      @gpu_seconds = 0.0
      @poisoned = false
    end

    private def allocate(count : Int32, *, shared : Bool = false) : View
      buffer = ML::MetalBuffer.new(count.to_i64 * 4, shared ? ML::StorageMode::Shared : ML::StorageMode::Private)
      @buffers << buffer
      View.new(buffer)
    end

    # Grow between completed commands. A failed allocation leaves the prior
    # scratch intact. The shared logits buffer stays stable across checkpoints.
    private def reserve_rows(count : Int32) : Nil
      return if count <= @scratch_rows
      resize_scratch(count.next_power_of_two)
    end

    private def resize_scratch(capacity : Int32) : Nil
      widths = {hidden: 3072, input_h: 3072, state: 3072, loop_input: 3072,
                norm: 3072, delta: 3072, projected: 3072,
                adapter: 256, ffn: 12288, alpha: 96, beta: 288,
                workspace: @gdp.first.config.workspace_elements}
      fresh = {} of Symbol => View
      begin
        widths.each do |key, width|
          count_floats = width.to_i64 * capacity
          if key == :workspace && @context > 4096
            count_floats = Math.max(count_floats, Ops.attention_scratch_rows(@context, capacity).to_i64 * Ops::ATTENTION_PARTIAL_FLOATS)
          end
          fresh[key] = View.new(ML::MetalBuffer.new(count_floats * 4, ML::StorageMode::Private))
        end
      rescue ex
        fresh.each_value { |view| view.buffer.release }
        raise ex
      end
      fresh.each do |key, view|
        @scratch[key]?.try &.buffer.release
        @scratch[key] = view
      end
      @scratch_rows = capacity
    end

    private def submit(*, decode_rows : Bool = false, & : Ops ->) : ML::Metal::CommandBuffer
      cmd = ML::Metal::CommandBuffer.new
      begin
        enc = ML::Metal::ComputeEncoder.new(cmd)
        begin
          yield Ops.new(enc, @weights, @strict_prefill, tile_scratch: @scratch[:workspace], decode_rows: decode_rows)
        ensure
          enc.end_encoding
        end
      rescue ex
        cmd.discard
        raise ex
      end
      cmd.commit
      cmd
    end

    private def command(*, decode_rows : Bool = false, & : Ops ->) : Nil
      cmd = submit(decode_rows: decode_rows) { |op| yield op }
      @gpu_seconds += cmd.wait_gpu_elapsed_seconds? || 0.0
    end

    # Start the input stack while the CPU encodes the recurrent layers.
    # Both submissions use the same serial queue. The caller reserves all
    # scratch before entry and cannot reuse it until both commands finish.
    private def forward_command(tokens : Array(Int32), pos : Int32, output : OutputRows, trace : Bool,
                                stop : Int32, & : Ops ->) : Nil
      n = tokens.size
      # A wide prefill over a long prefix can exceed the macOS command
      # watchdog. Keep the row tiling and the KV prefix intact. Complete
      # each attention visit before submitting the next group of layers.
      if n > 1 && pos + n > 4096
        first = 0
        stop.times do |index|
          next unless @layout.layers[index].kind.attention?
          command do |op|
            op.embed(tokens, rows(:hidden, n)) if first == 0
            forward_layers(op, pos, n, :all, trace, first, index + 1)
          end
          first = index + 1
        end
        command do |op|
          op.embed(tokens, rows(:hidden, n)) if first == 0
          forward_layers(op, pos, n, output, trace, first, stop)
          yield op
        end
        return
      end
      split = 0
      if n == 1 && !trace && !@strict_prefill && @weights.inspector.quantized?
        split = @weights.inspector.config.input_layers
        early = submit do |op|
          op.embed(tokens, rows(:hidden, 1))
          forward_layers(op, pos, 1, :all, false, 0, split)
        end
      end
      begin
        command do |op|
          op.embed(tokens, rows(:hidden, n)) unless early
          forward_layers(op, pos, n, output, trace, split, stop)
          yield op
        end
      ensure
        # Drain the prefix even if encoding or submitting the suffix failed.
        @gpu_seconds += early.wait_gpu_elapsed_seconds? || 0.0 if early
      end
    end

    # Each (i,L) has a distinct condition. The exit block uses the final i.
    private def prepare(op : Ops) : Nil
      basis = @scratch[:ffn].slice(0, 512)
      up = @scratch[:adapter].slice(0, 256)
      cond = @scratch[:delta].slice(0, 256)
      @layout.loops.times do |i|
        op.kernel("dory2_frequencies", basis)
        op.encoder.set_value(i.to_u32, 1)
        op.encoder.set_value(@layout.loops.to_u32, 2)
        op.encoder.dispatch_1d(512)
        op.linear("loop_cond_up", basis, up)
        op.map("dory2_silu", up)
        op.linear("loop_cond_down", up, cond)
        entry = Entry.new(allocate(3072), allocate(3072), allocate(3072), allocate(3072))
        if i > 0
          op.linear("loop_entry_gamma", cond, entry.gamma)
          op.linear("loop_entry_beta", cond, entry.beta)
          op.linear("loop_input_mix", cond, entry.mix)
        end
        op.linear("loop_exit_gate", cond, entry.exit_gate)
        @entries << entry
        @layout.layers.each do |layer|
          next unless layer.condition_index == i
          prefix = "blk.#{layer.physical}.loop_"
          mod = Modulation.new(allocate(3072), allocate(3072), allocate(3072), allocate(256))
          op.linear(prefix + "gamma", cond, mod.gamma)
          op.linear(prefix + "beta", cond, mod.beta)
          op.linear(prefix + "gate", cond, mod.gate)
          op.linear(prefix + "adapter_gate", cond, mod.adapter)
          @mods[layer.logical] = mod
        end
      end
    end

    # Snapshot a boundary before the next layer can reuse its scratch.
    private def capture(op : Ops, name : String, value : View) : Nil
      dst = @trace[name] ||= allocate((value.size // 4).to_i32, shared: true)
      op.map("dory2_copy", dst, value)
    end

    private def rows(key : Symbol, count : Int32) : Rows
      storage = @scratch[key]
      width = (storage.size // (4 * @scratch_rows)).to_i32
      Rows.new(storage.slice(0, width * count), count, width, width)
    end

    # Only these activations survive the boundary between loop iterations.
    # Drafts can direct a scalar prefix to its final verifier row.
    private def loop_rows(key : Symbol, count : Int32) : Rows
      rows(key, count)
    end

    # GDP, attention and FFN run in separate layers. Pack the mixed rows
    # into the same allocation as FFN, with their own smaller row pitch.
    private def mixed_rows(count : Int32) : Rows
      Rows.new(@scratch[:ffn].slice(0, 11264 * count), count, 11264, 11264)
    end

    private def gdp_inputs(layer : Layer, n : Int32, output : Rows)
      # The GDP core consumes the gate before ssm_out writes its result.
      {mixed_rows(n), output, rows(:alpha, n), rows(:beta, n)}
    end

    private def gdp_core(op : Ops, prefix : String, layer : Layer, mixed : Rows, z : Rows, alpha : Rows, beta : Rows) : Rows
      n = mixed.count
      block = @gdp[layer.state_slot.not_nil!]
      y = rows(:projected, n)
      conv, bias = @weights[prefix + "ssm_conv1d.weight"], @weights[prefix + "ssm_dt.bias"]
      a, norm = @weights[prefix + "ssm_a"], @weights[prefix + "ssm_norm.weight"]
      if n == 1
        block.encode_core(op.encoder, mixed.storage, z.storage, alpha.storage, beta.storage,
          conv, bias, a, norm, y.storage, @scratch[:workspace],
          source: @prior_gdp.try { |bank| bank[layer.state_slot.not_nil!] })
      else
        block.encode_prefill(op.encoder, mixed.storage, z.storage, alpha.storage, beta.storage,
          conv, bias, a, norm, y.storage, @scratch[:workspace], n)
      end
      y
    end

    # All projections in a layer share weights across the chunk. GDP state
    # advances in order and each attention query sees only its causal prefix.
    private def gdp(op : Ops, prefix : String, layer : Layer, x : Rows, output : Rows, trace : Bool, *,
                    residual_target : Rows? = nil, residual_gate : View? = nil) : Bool
      mixed, z, alpha, beta = gdp_inputs(layer, x.count, output)
      op.gdp_projections(prefix, x, mixed, z, alpha, beta)
      y = gdp_core(op, prefix, layer, mixed, z, alpha, beta)
      capture(op, "ssm_out-#{layer.logical}", y[0]) if trace && @trace_projection_inputs
      name = prefix + "ssm_out.weight"
      fused = false
      {% if flag?(:dory2_producer_residual) %}
        if target = residual_target
          fused = !trace && op.producer_residual?(name, y, target, residual_gate)
        end
      {% end %}
      op.project(name, y, output) unless fused
      if trace && layer.logical == 0
        capture(op, "dory_gdp_input-0", x[0])
        capture(op, "dory_gdp_v_proj-0", mixed[0].slice(0, 9216))
        capture(op, "dory_gdp_k_proj-0", mixed[0].slice(9216, 1536))
        capture(op, "dory_gdp_q_proj-0", mixed[0].slice(10752, 512))
        capture(op, "dory_gdp_gated_norm-0", y[0])
        capture(op, "dory_gdp_out-0", output[0])
      end
      fused
    end

    # Return a packed suffix without copying. The layer scratch is packed.
    private def tail_rows(value : Rows, count : Int32) : Rows
      unless count.in?(1..value.count) && value.width == value.stride
        raise ArgumentError.new("Invalid Dory2 row suffix")
      end
      storage = value.storage.slice((value.count - count) * value.stride, count * value.stride)
      Rows.new(storage, count, value.width, value.stride)
    end

    private def attend(op : Ops, slot : Int32, q : Rows, k : Rows, v : Rows, pos : Int32, output : Rows) : Nil
      op.attention(q, k, v, @kv[slot], pos, output, @scratch[:workspace])
    end

    private def layer_step(op : Ops, layer : Layer, pos : Int32, n : Int32, trace : Bool, ffn_rows : Int32,
                           previous_gate : View? = nil, defer_residual : Bool = false) : View?
      prefix = "blk.#{layer.physical}."
      hidden, x, delta = rows(:hidden, n), rows(:norm, n), rows(:delta, n)
      mod = @mods[layer.logical]?
      residual_fused = false
      if mod
        {% if flag?(:dory2_rms_adapter) %}
          op.norm_adapter(prefix, hidden, x, rows(:adapter, n), mod.gamma, mod.beta, mod.adapter, delta, trace: trace)
        {% else %}
          {% if flag?(:dory2_residual_norm) %}
            if previous_gate
              op.residual_norm(hidden, delta, previous_gate, prefix + "attn_norm.weight", x, {mod.gamma, mod.beta})
            else
              op.norm(hidden, prefix + "attn_norm.weight", x, {mod.gamma, mod.beta})
            end
          {% else %}
            op.norm(hidden, prefix + "attn_norm.weight", x, {mod.gamma, mod.beta})
          {% end %}
          op.adapter(prefix, x, rows(:adapter, n), mod.adapter, delta)
        {% end %}
      else
        op.norm(hidden, prefix + "attn_norm.weight", x)
      end
      if trace && @trace_projection_inputs && !layer.kind.attention?
        capture(op, "projection-#{layer.logical}", x[0])
      end
      case layer.kind
      in .gdp?
        {% if flag?(:dory2_producer_residual) %}
          residual_fused = gdp(op, prefix, layer, x, delta, trace,
            residual_target: hidden, residual_gate: mod.try &.gate)
        {% else %}
          gdp(op, prefix, layer, x, delta, trace)
        {% end %}
      in .mlp?
        if ffn_rows < n
          # Keep the full adapter projection above so its tile shape stays
          # unchanged. Only the terminal FFN and residual use this suffix.
          hidden = tail_rows(hidden, ffn_rows)
          x = tail_rows(x, ffn_rows)
          delta = tail_rows(delta, ffn_rows)
          n = ffn_rows
        end
        ff = rows(:ffn, n)
        op.ffn_up(prefix + "ffn_up.weight", x, ff)
        capture(op, "ffn_down-#{layer.logical}", ff[0]) if trace && @trace_projection_inputs
        name = prefix + "ffn_down.weight"
        # Existing modulated Q6 dense and sparse Q4 projections keep their
        # fused path. Verifier rows always retain the reference reduction.
        return nil if mod && !trace && op.ffn_down_residual?(name, ff, hidden, mod.gate)
        {% if flag?(:dory2_producer_sparse) %}
          if !mod && !trace && !@strict_prefill && !op.decode_rows? &&
             op.sparse_down_add?(name, ff, hidden)
            return nil
          end
        {% end %}
        {% if flag?(:dory2_producer_residual) %}
          return nil if !trace && op.producer_residual?(name, ff, hidden, mod.try &.gate)
        {% end %}
        op.project(name, ff, delta)
      in .attention?
        mixed = mixed_rows(n)
        q = mixed.slice(0, 3072)
        k = mixed.slice(3072, 1024)
        v = mixed.slice(4096, 1024)
        op.project(prefix + "attn_q.weight", x, q)
        op.project(prefix + "attn_k.weight", x, k)
        op.project(prefix + "attn_v.weight", x, v)
        projected = rows(:projected, n)
        # Split attention runs between projections, outside GDP and weight packing.
        attend(op, layer.kv_slot.not_nil!, q, k, v, pos, projected)
        name = prefix + "attn_output.weight"
        {% if flag?(:dory2_producer_residual) %}
          residual_fused = !trace && op.producer_residual?(name, projected, hidden, mod.try &.gate)
        {% end %}
        op.project(name, projected, delta) unless residual_fused
      end
      unless residual_fused
        if mod
          return mod.gate if defer_residual
          op.map("dory2_residual", hidden, delta, mod.gate)
        else
          op.map("dory2_add", hidden, delta)
        end
      end
      capture(op, "l_out-#{layer.logical}", hidden[0]) if trace && (layer.logical.in?({0, 1, 5, 13}) || layer.physical == 14)
      nil
    end

    private def forward(op : Ops, tokens : Array(Int32), pos : Int32, output : OutputRows, trace : Bool) : Nil
      n = tokens.size
      op.embed(tokens, rows(:hidden, n))
      forward_layers(op, pos, n, output, trace, 0, @layout.layers.size)
    end

    private def enter_loop(op : Ops, n : Int32, i : Int32) : Nil
      hidden, h, state = rows(:hidden, n), loop_rows(:input_h, n), loop_rows(:state, n)
      input = rows(:loop_input, n)
      if i == 0
        # Preserve the initial hidden value for both recurrent inputs.
        op.kernel("dory2_loop_init", hidden.storage, h.storage, state.storage, input.storage)
        op.encoder.dispatch_1d(3072 * n)
      else
        op.kernel("dory2_loop_input", input.storage, state.storage, h.storage)
        op.encoder.dispatch_1d(3072 * n)
        entry = @entries[i]
        op.norm(input, "loop_entry_norm.weight", hidden, {entry.gamma, entry.beta})
        op.map("dory2_mix", hidden, h, entry.mix)
      end
    end

    # At a recurrent boundary only input_h and state cross to the next loop.
    private def forward_layers(op : Ops, pos : Int32, n : Int32, output : OutputRows, trace : Bool,
                               first : Int32, stop : Int32) : Nil
      hidden, state = rows(:hidden, n), loop_rows(:state, n)
      input = rows(:loop_input, n)
      {% if flag?(:dory2_residual_norm) %}
        # A pending gate refers to the immediately preceding layer's delta
        # scratch. Only defer when its consumer runs in this command. In
        # particular, do not cross loop entry/exit or a skipped terminal MLP.
        can_defer = n == 1 && !trace && !@strict_prefill && !op.decode_rows? &&
                    @weights.inspector.quantized? && !output.none?
        previous_gate = nil.as(View?)
      {% end %}
      (first...stop).each do |index|
        layer = @layout.layers[index]
        enter_loop(op, n, layer.loop_index.not_nil!) if layer.physical == 14
        ffn_rows = n
        if layer.logical == @layout.layers.size - 1 && layer.section.output? && layer.kind.mlp? &&
           !output.all? && !trace && !@strict_prefill && @weights.inspector.quantized?
          # The terminal MLP has no persistent state. Earlier commands have
          # no output consumer, and the final command consumes its last row.
          next if output.none?
          # Preserve the original 64-row GEMM tile and its reduction order.
          ffn_rows = 64 if n >= 128 && n % 64 == 0
        end
        {% if flag?(:dory2_residual_norm) %}
          defer_residual = can_defer && index + 1 < stop && layer.physical != 37 &&
                           @layout.layers[index + 1].physical != 14 && @mods.has_key?(index + 1)
          next_gate = layer_step(op, layer, pos, n, trace, ffn_rows, previous_gate, defer_residual)
          previous_gate = next_gate
        {% else %}
          layer_step(op, layer, pos, n, trace, ffn_rows)
        {% end %}
        if layer.physical == 37
          i = layer.loop_index.not_nil!
          # The layer has finished reading the normalized input.
          update = rows(:norm, n)
          op.linear("state_update", input, update)
          op.kernel("dory2_loop_exit", state.storage, hidden.storage, update.storage, @weights["state_alpha.weight"], @entries[i].exit_gate)
          op.encoder.set_value(i.to_u32, 5)
          op.encoder.set_value((i == @layout.loops - 1 ? 1_u32 : 0_u32), 6)
          op.encoder.dispatch_1d(3072 * n)
          capture(op, "dory_loop_state-#{i}", state[0]) if trace
        end
      end
      return unless output.last?
      norm, logits = rows(:norm, n)[n - 1], @scratch[:logits]
      op.norm(hidden[n - 1], "output_norm.weight", norm)
      capture(op, "result_norm", norm) if trace
      op.project("output.weight", norm, logits)
      @argmax.not_nil!.encode(op.encoder, ArgmaxView.new(logits.buffer, logits.offset, logits.size))
    end

    # An attention visit occupies a whole command. Bound both its preceding
    # layer stack and its query/key work, including on an interactive GPU.
    # Halving keeps wide chunks on the original 64-row GEMM tile boundaries.
    private def bounded_rows(count : Int32) : Int32
      return count if @position + count <= 4096
      limit = 256
      pairs = @strict_prefill ? 4 * 1024 * 1024 : 32 * 1024 * 1024
      while limit * (@position + limit) > pairs
        limit //= 2
      end
      Math.min(count, limit)
    end

    # Append a known continuation. Only the final row needs the vocabulary head.
    # The bounded command size keeps long prompts from building an unbounded graph.
    def append(ids : Array(Int32), chunk : Int32 = @default_chunk, *, trace : Bool = false) : Int32
      ensure_live!
      raise ArgumentError.new("Empty Dory2 input") if ids.empty?
      raise ArgumentError.new("Dory2 context exceeded") if ids.size > @context - @position
      raise ArgumentError.new("Dory2 token out of range") unless ids.all? { |id| 0 <= id < 131072 }
      raise ArgumentError.new("Dory2 chunk must be in 1..#{MAX_CHUNK}") unless chunk.in?(1..MAX_CHUNK)
      raise ArgumentError.new("Trace one token at a time") if trace && ids.size != 1
      begin
        finish = @position + ids.size
        offset = 0
        # Keep existing strict and BF16 command boundaries even if a caller
        # requests the maximum supported chunk.
        limit = @default_chunk == REFERENCE_CHUNK ? Math.min(chunk, REFERENCE_LIMIT) : chunk
        while offset < ids.size
          remaining = ids.size - offset
          count = bounded_rows(Math.min(limit, remaining))
          # Only the wide quantized path can absorb a final full GEMM tile.
          # Preserve shorter tails that select a different reduction.
          aligned_end = limit == MAX_CHUNK && count == remaining && count % 64 == 0
          count -= count % REFERENCE_CHUNK if count > REFERENCE_CHUNK && !aligned_end
          reserve_rows(count)
          slice = ids[offset, count]
          output = @position + slice.size == finish ? OutputRows::Last : OutputRows::None
          forward_command(slice, @position, output, trace, @layout.layers.size) { }
          @position += count
          offset += count
        end
        @trace_valid = trace
        @argmax.not_nil!.read
      rescue ex
        @poisoned = true
        raise ex
      end
    end

    def logits : Array(Float32)
      ensure_live!
      raise IO::Error.new("No Dory2 output") if @position == 0
      @scratch[:logits].buffer.read(131072)
    end

    def trace_values : Hash(String, Array(Float32))
      ensure_live!
      raise IO::Error.new("No current Dory2 trace") unless @trace_valid
      @trace.transform_values { |v| v.buffer.read((v.size // 4).to_i32) }
    end

    private def ensure_live! : Nil
      raise IO::Error.new("Closed Dory2 session") if @closed
      raise IO::Error.new("Reset Dory2 session after a failed command") if @poisoned
    end
  end
end
