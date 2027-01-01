require "spec"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "../src/ml/models/dory2/metal/k6_session"
  require "../src/ml/models/dory2/metal/k6_pages_attention"
  require "../src/ml/models/dory2/metal/k6_page_plan"
  require "../src/ml/metal/process_lease"

  private alias K6CapacityView = ML::Dory2::View
  private alias K6CapacityRows = ML::Dory2::Metal::Rows
  private alias K6CapacityPrefix = ML::Dory2::Metal::K6PagesPrefix
  private alias K6CapacityPlan = ML::Dory2::Metal::K6PagePlan
  private alias K6CapacityOps = ML::Dory2::Metal::Ops

  private class K6CapacityProbeSession < ML::Dory2::Metal::K6Session
    def seed_dense_cache!(position : Int32, prefix_rows : Int32) : Nil
      raise ArgumentError.new("Expected a nine-slot 256K session") unless @kv.size == 9 && @context == 262_144

      row_bytes = ML::Dory2::Metal::Ops::KV_BYTES_PER_TOKEN
      slot_bytes = @context.to_i64 * row_bytes
      prefix_bytes = prefix_rows.to_i64 * row_bytes
      suffix_bytes = slot_bytes - prefix_bytes
      raise ArgumentError.new("Invalid synthetic prefix size") unless prefix_bytes > 0 && suffix_bytes > 0

      @kv.each do |slot|
        slot.size.should eq(slot_bytes)
        slot.buffer.storage_mode.private?.should be_true
        slot.offset.should eq(0)
      end
      @kv.map(&.buffer.object_id).uniq.size.should eq(9)
      ML::Metal::Dispatch.execute_blit do |blit|
        @kv.each do |slot|
          blit.fill_buffer(slot.buffer, 0x3c_u8, slot.offset.to_i32, prefix_bytes.to_i32)
          blit.fill_buffer(slot.buffer, 0_u8, (slot.offset + prefix_bytes).to_i32, suffix_bytes.to_i32)
        end
      end
      @position = position
    end

    # Exercise the normal capture allocation and release path. The synthetic
    # dense history has no prefill commands, so inject uniform queries here.
    def seed_page_queries!(span : Int32) : Nil
      position = @position
      @position = 0
      begin
        capture_page_queries!(position, span)
      ensure
        @position = position
      end
      ML::Metal::Dispatch.execute_blit do |blit|
        @page_queries.each { |view| blit.fill_buffer(view.buffer, 0_u8, 0, view.size.to_i32) }
      end
      @page_query_hits.fill(8)
    end

    def seed_tie_queries!(hot_rows : Int32) : Nil
      position = @position
      @position = 0
      begin
        capture_tie_queries!(position, hot_rows)
      ensure
        @position = position
      end
      ML::Metal::Dispatch.execute_blit do |blit|
        (@page_queries + @early_queries).each do |view|
          blit.fill_buffer(view.buffer, 0_u8, 0, view.size.to_i32)
        end
      end
      @page_query_hits.fill(8)
      @early_query_hits.fill(8)
    end

    def seed_split_queries!(hot_rows : Int32) : Nil
      position = @position
      @position = 0
      begin
        capture_split_queries!(position, hot_rows)
      ensure
        @position = position
      end
      ML::Metal::Dispatch.execute_blit do |blit|
        (@page_queries + @early_queries).each do |view|
          blit.fill_buffer(view.buffer, 0_u8, 0, view.size.to_i32)
        end
      end
      @page_query_hits.fill(8)
      @early_query_hits.fill(8)
    end

    # A uniform prefix would only test the seed. Alternate two K pages at
    # the last visit and reverse the sign of Q between captures, so both
    # rankings have more candidates than the FP16 quota. Visit zero remains
    # uniform for the analytic attention check below.
    def seed_signed_exchanges! : Nil
      staging = ML::MetalBuffer.new(128_i64 * 4096, ML::StorageMode::Shared)
      begin
        data = staging.contents.as(UInt16*)
        values = {0_u16, 0x3400_u16, 0x3800_u16, 0x3c00_u16}
        128.times do |row|
          1024.times do |i|
            data[row * 2048 + i] = row < 64 ? 0x4000_u16 : 0xc000_u16
            data[row * 2048 + 1024 + i] = values[i % 4]
          end
        end
        ML::Metal::Dispatch.execute_blit do |blit|
          64.times do |pair|
            blit.copy_buffer(staging, 0, @kv[8].buffer, pair * 128 * 4096, 128 * 4096)
          end
          # Both byte patterns are finite Float32s with opposite signs.
          blit.fill_buffer(@early_queries[8].buffer, 0x3e_u8, 0, 8 * 3072 * sizeof(Float32))
          blit.fill_buffer(@page_queries[8].buffer, 0xbe_u8, 0, 8 * 3072 * sizeof(Float32))
        end
      ensure
        staging.release
      end
    end

    def slot_for_test(index : Int32) : K6CapacityView
      @kv[index]
    end

    def packed_prefixes_for_test : Array(K6CapacityPrefix)
      @prefixes.map { |prefix| prefix.as(K6CapacityPrefix) }
    end
  end

  private def k6_capacity_warm_page_pipelines(session : K6CapacityProbeSession, policy : String) : Nil
    view = session.slot_for_test(0)
    scores = if K6CapacityPlan.paired_seed_policy?(policy)
               earlier = ML::MetalBuffer.from_array(Array.new(8 * 3072, 0_f32))
               final = ML::MetalBuffer.from_array(Array.new(8 * 3072, 0_f32))
               begin
                 earlier_view = K6CapacityView.new(earlier)
                 final_view = K6CapacityView.new(final)
                 plan = K6CapacityPlan.new(64, 80, policy)
                 early_scores = K6CapacityPrefix.output_scores(view, 64, 72, earlier_view, 8)
                 late_scores = K6CapacityPrefix.output_scores(view, 64, 80, final_view, 8)
                 plan.select(0, early_scores)
                 plan.select(0, late_scores)
                 early_scores
               ensure
                 final.release
                 earlier.release
               end
             elsif K6CapacityPlan.split_policy?(policy)
               earlier = ML::MetalBuffer.from_array(Array.new(8 * 3072, 0_f32))
               final = ML::MetalBuffer.from_array(Array.new(8 * 3072, 0_f32))
               begin
                 earlier_view = K6CapacityView.new(earlier)
                 final_view = K6CapacityView.new(final)
                 plan = K6CapacityPlan.new(64, 80, policy)
                 seed_scores = K6CapacityPrefix.output_scores(view, 64, 72, earlier_view, 8)
                 seed = plan.select(0, seed_scores)
                 replacements = K6CapacityPrefix.joint_scores(view, 64, 72, earlier_view, seed)
                 proposal = plan.joint_proposal(seed, replacements)
                 errors = K6CapacityPrefix.joint_errors(view, 64, 80, final_view, seed, proposal)
                 errors.size.should eq(8)
                 seed_scores
               ensure
                 final.release
                 earlier.release
               end
             elsif K6CapacityPlan.joint_policy?(policy)
               query = ML::MetalBuffer.from_array(Array.new(8 * 3072, 0_f32))
               begin
                 query_view = K6CapacityView.new(query)
                 output = K6CapacityPrefix.output_scores(view, 64, 72, query_view)
                 plan = K6CapacityPlan.new(64, 72, policy)
                 seed = plan.select(0, output)
                 replacements = K6CapacityPrefix.joint_scores(view, 64, 72, query_view, seed)
                 proposal = plan.joint_proposal(seed, replacements)
                 errors = K6CapacityPrefix.joint_errors(view, 64, 72, query_view, seed, proposal)
                 errors.size.should eq(8)
                 output
               ensure
                 query.release
               end
             elsif K6CapacityPlan.output_policy?(policy)
               query = ML::MetalBuffer.from_array(Array.new(8 * 3072, 0_f32))
               begin
                 K6CapacityPrefix.output_scores(view, 64, 72, K6CapacityView.new(query))
               ensure
                 query.release
               end
             else
               K6CapacityPrefix.scores(view, 64)
             end
    scores.size.should eq(8)
    prefix = nil.as(K6CapacityPrefix?)
    begin
      prefix = K6CapacityPrefix.pack(view, 64, Array(UInt8).new(8, 4_u8))
    ensure
      prefix.try { |packed| packed.packed.buffer.release }
    end
  end

  describe "Dory2 actual K6 page capacity freeze" do
    it "freezes all nine 256K session slots into the 3 GiB resident budget" do
      path = ENV["DORY2_Q4_GGUF"]?
      pending!("Set DORY2_GPU_TESTS=1, DORY2_K6_CAPACITY=1 and DORY2_Q4_GGUF") unless ENV["DORY2_GPU_TESTS"]? == "1" && ENV["DORY2_K6_CAPACITY"]? == "1" && path

      lease = ML::Metal::ProcessLease.acquire
      weights = nil.as(ML::Dory2::Metal::Weights?)
      session = nil.as(K6CapacityProbeSession?)
      late_buffers = [] of ML::MetalBuffer
      map_stage = nil.as(ML::MetalBuffer?)
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        weights = ML::Dory2::Metal::Weights.new(path.not_nil!)

        context = 262_144
        policy = ENV.fetch("DORY2_K6_CAPACITY_POLICY", "k46")
        # Reserve the entire trial horizon inside the same 1,024-row tail.
        remaining = policy == "k46-signed" ? 3 : 1
        position = context - remaining
        hot_rows = 1_024 - remaining
        cold_rows = position - hot_rows
        slots = 9
        row_bytes = K6CapacityOps::KV_BYTES_PER_TOKEN
        dense_slot_bytes = context.to_i64 * row_bytes
        dense_kv_bytes = slots.to_i64 * dense_slot_bytes
        hot_bytes = (context - cold_rows).to_i64 * row_bytes
        max_bytes = 3_i64 << 30

        session = K6CapacityProbeSession.new(weights, 2, context)
        session.layout.kv_slots.should eq(slots)
        # The GDP state is explicitly zeroed. The synthetic cache does not
        # represent a chronological prefill or a language-quality test.
        session.reset
        session.seed_dense_cache!(position, cold_rows)
        session.position.should eq(position)
        (policy == "k46" || K6CapacityPlan.output_policy?(policy)).should be_true
        k6_capacity_warm_page_pipelines(session.not_nil!, policy)

        plan = K6CapacityPlan.new(cold_rows, context, policy)
        plan.entries.should eq((cold_rows + 63) // 64 * 8)
        device = ML::Metal::Device.instance
        allocated_before = device.current_allocated_size
        non_kv_baseline = allocated_before - dense_kv_bytes
        non_kv_baseline.should be >= 0_i64
        live_before = ML::MetalBuffer.stats[:live_bytes]

        if K6CapacityPlan.paired_seed_policy?(policy) || K6CapacityPlan.split_policy?(policy)
          session.seed_split_queries!(hot_rows)
        elsif K6CapacityPlan.tie_policy?(policy)
          session.seed_tie_queries!(hot_rows)
        elsif K6CapacityPlan.output_policy?(policy)
          session.seed_page_queries!(K6CapacityPlan.spread_policy?(policy) ? hot_rows : 8)
        end
        if policy == "k46-signed"
          before_fixture = device.current_allocated_size
          session.seed_signed_exchanges!
          puts "Dory2 signed fixture device delta=#{device.current_allocated_size - before_fixture}"
          session.freeze_k6_signed!(hot_rows, 42)
          signed = session.signed_choice || raise "Missing signed choice in capacity check"
          signed.inputs.first.should eq(42)
          signed.inputs.size.should eq(3)
          signed.swaps.size.should eq(4)
          signed.swaps.all? { |swap| swap.first == 8 }.should be_true
          signed.singles.size.should eq(4)
          puts "Dory2 signed capacity swaps=#{signed.swaps.size} proposal=#{signed.proposal} winner=#{signed.winner}"
          session.position.should eq(position)
        elsif policy == "k46-logit"
          session.freeze_k6_logit!(hot_rows, 42)
          choice = session.logit_choice || raise "Missing Dory2 k46-logit choice in capacity check"
          choice.token.should eq(42)
          (choice.early_margin - choice.late_margin).abs.should be <= 0.000001
          choice.winner.should eq("k46-out")
        else
          session.freeze_k6_pages!(hot_rows, policy)
        end
        # The live allocation counter records requested buffer sizes, independent
        # of device alignment and the driver's deferred release of retired buffers.
        peak = ML::MetalBuffer.stats[:peak_bytes]
        allocated_immediate = device.current_allocated_size
        sleep 200.milliseconds
        allocated_200ms = device.current_allocated_size
        sleep 800.milliseconds
        allocated_1s = device.current_allocated_size

        requested_bytes = plan.bytes * slots + hot_bytes * slots
        requested_bytes.should eq(session.kv_bytes)
        requested_bytes.should be <= max_bytes
        live_after = ML::MetalBuffer.stats[:live_bytes]
        expected_live_after = live_before - dense_kv_bytes + requested_bytes
        live_after.should eq(expected_live_after)

        # Two bits per head-page, including the final partial page. Count the
        # actual retained bytes independently of the quota reservation.
        host_map_bytes = session.page_modes_retained_bytes
        host_map_bytes.should eq(slots.to_i64 * plan.entries // 4)
        puts "Dory2 actual K6 freeze policy=#{policy} " +
             "requested_bytes=#{requested_bytes} max_bytes=#{max_bytes} host_map_bytes=#{host_map_bytes} " +
             "live_before=#{live_before} live_after=#{live_after} expected_live_after=#{expected_live_after} " +
             "current_before=#{allocated_before} current_immediate=#{allocated_immediate} " +
             "current_200ms=#{allocated_200ms} current_1s=#{allocated_1s} requested_peak=#{peak} " +
             "non_kv_baseline=#{non_kv_baseline} " +
             "net_before=#{allocated_before - non_kv_baseline} " +
             "net_immediate=#{allocated_immediate - non_kv_baseline} " +
             "net_200ms=#{allocated_200ms - non_kv_baseline} " +
             "net_1s=#{allocated_1s - non_kv_baseline} " +
             "net_requested_peak=#{peak - live_before + dense_kv_bytes}"

        (allocated_1s - non_kv_baseline).should be >= requested_bytes
        # Charge a separate conservative allowance for the small signed
        # decision log. This is a cache budget, not whole-process RSS.
        audit_reserve = policy == "k46-signed" ? 4096 : 0
        (allocated_1s - non_kv_baseline + host_map_bytes + audit_reserve).should be <= max_bytes

        modes_by_slot = session.page_modes
        modes_by_slot.size.should eq(slots)
        prefixes = session.packed_prefixes_for_test
        prefixes.size.should eq(slots)
        map_entries = plan.entries
        map_bytes = map_entries.to_i64 * sizeof(UInt32)
        map_stage = ML::MetalBuffer.new(map_bytes, ML::StorageMode::Shared)

        prefixes.each_with_index do |prefix, slot_index|
          modes = modes_by_slot[slot_index]
          prefix.rows.should eq(cold_rows)
          prefix.packed.size.should eq(plan.bytes)
          prefix.packed.buffer.storage_mode.private?.should be_true
          modes.size.should eq(plan.entries)
          modes.count(4_u8).should eq(plan.entries - plan.six - plan.exact)
          modes.count(6_u8).should eq(plan.six)
          modes.count(16_u8).should eq(plan.exact)
          modes.first(8).should eq(Array.new(8, 16_u8)) if K6CapacityPlan.first_policy?(policy)

          ML::Metal::Dispatch.execute_blit do |blit|
            blit.copy_buffer(prefix.packed.buffer, prefix.packed.offset.to_i32,
              map_stage, 0, map_bytes.to_i32)
          end
          actual_map = map_stage.contents.as(UInt32*)
          cursor = map_bytes
          modes.each_with_index do |mode, entry|
            page_bytes, tag = case mode
                              when  4_u8 then {9_728_i64, 0_u32}
                              when  6_u8 then {13_824_i64, 1_u32}
                              when 16_u8 then {32_768_i64, 2_u32}
                              else
                                raise "Unexpected K6 page mode #{mode}"
                              end
            actual_map[entry].should eq(cursor.to_u32 | tag)
            cursor += page_bytes
          end
          cursor.should eq(prefix.packed.size)
          session.slot_for_test(slot_index).size.should eq(hot_bytes)
          session.slot_for_test(slot_index).buffer.storage_mode.private?.should be_true
        end
        map_stage.release
        map_stage = nil

        input = ML::MetalBuffer.from_array(Array(Float32).new(5_120, 0.0_f32))
        late_buffers << input
        input_view = K6CapacityView.new(input)
        q = K6CapacityRows.new(input_view.slice(0, 3_072), 1, 3_072, 11_264)
        k = K6CapacityRows.new(input_view.slice(3_072, 1_024), 1, 1_024, 11_264)
        v = K6CapacityRows.new(input_view.slice(4_096, 1_024), 1, 1_024, 11_264)
        output = ML::MetalBuffer.new(3_072_i64 * sizeof(Float32))
        late_buffers << output
        output_rows = K6CapacityRows.new(K6CapacityView.new(output), 1, 3_072, 3_072)
        planes = (position + 4_096) // 4_096
        scratch = ML::MetalBuffer.new((planes + 1).to_i64 * K6CapacityOps::ATTENTION_PARTIAL_FLOATS *
                                      sizeof(Float32))
        late_buffers << scratch

        command = ML::Metal::CommandBuffer.new
        encoder = ML::Metal::ComputeEncoder.new(command)
        begin
          op = K6CapacityOps.new(encoder, weights, decode_rows: true)
          op.attention_k6_pages(q, k, v, session.slot_for_test(0),
            prefixes[0], position, output_rows,
            K6CapacityView.new(scratch))
        ensure
          encoder.end_encoding
        end
        command.commit_and_wait

        expected_value = (1.0_f32 + 60.0_f32 / 1024) * cold_rows.to_f32 / (position + 1).to_f32
        output_values = output.contents.as(Float32*)
        max_error = 0.0_f32
        3_072.times do |index|
          value = output_values[index]
          value.finite?.should be_true
          max_error = Math.max(max_error, (value - expected_value).abs)
        end
        puts "Dory2 actual K6 freeze attention expected=#{expected_value} max_error=#{max_error}"
        max_error.should be <= 0.0001_f32

        # The direct check above did not advance the session. The public
        # appends must rewrite each trial slot and traverse all nine visits.
        remaining.times { session.append([42]).should be >= 0 }
        session.position.should eq(context)
        session.logits.all?(&.finite?).should be_true
        session.kv_bytes.should eq(requested_bytes)
        expect_raises(ArgumentError, /context exceeded/) { session.append([42]) }
      ensure
        map_stage.try(&.release)
        late_buffers.reverse_each(&.release)
        session.try(&.close)
        weights.try(&.close)
        lease.close
      end
    end
  end
{% end %}
