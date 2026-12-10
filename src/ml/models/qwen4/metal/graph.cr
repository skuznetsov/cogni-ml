require "../checkpoint"
require "./mapped_weights"
require "./mhc"
require "./recurrent"
require "./attention"
require "./ple"
require "./greedy_head"
require "./strict_argmax"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "fiber/execution_context/isolated"

  module ML::GGUF::Qwen4::Metal
    # Resident advances use one command. Windowed commands finish within a
    # layer so its weights can be released before binding the next layer.
    class Graph
      alias View = ExpertProjection::View
      alias Config = Recurrent::Config | AttentionConfig
      alias Layer = RecurrentBlock | AttentionBlock
      private alias WidePle = Bytes | Checkpoint::MappedPle

      MAX_PREFILL_BATCH          = 512
      MAX_FAST_PREFILL_BATCH     = BatchProjection::MAX_TOKENS
      MAX_WINDOWED_PREFILL_BATCH = 128
      MAX_MTP_PREFILL_BATCH      =  64

      def self.max_prefill_batch(resident : Bool, mtp : Bool, *, fast_prefill : Bool = false) : Int32
        return MAX_MTP_PREFILL_BATCH if mtp && !fast_prefill
        return MAX_FAST_PREFILL_BATCH if resident && fast_prefill
        resident ? MAX_PREFILL_BATCH : MAX_WINDOWED_PREFILL_BATCH
      end

      private record Activation, primary : View, secondary : View, mixed : View, inject : View, ple : View

      private struct LayerWeights
        def initialize(@weights : MappedWeights, @encoder : ML::Metal::ComputeEncoder, @prefix : String)
        end

        def project(suffix : String, input : View, output : View, in_dim : Int32, out_dim : Int32,
                    tokens : Int32 = 1) : Nil
          @weights.encode_project(@encoder, @prefix + suffix, input, output, in_dim, out_dim, tokens)
        end

        def q8_projection_view?(suffix : String, in_dim : Int32, out_dim : Int32) : View?
          info = @weights.tensor(@prefix + suffix)
          if info.type.q8_0? && info.dims.size == 2 && info.dims[0] == in_dim && info.dims[1] == out_dim
            @weights.tensor_view(info)
          end
        end

        def q6_mhc_up_view?(suffix : String) : View?
          info = @weights.tensor(@prefix + suffix)
          if info.type.q6_k? && info.dims.size == 2 && info.dims[0] == 256 && info.dims[1] == 8192
            @weights.tensor_view(info)
          end
        end

        def vector(suffix : String) : View
          @weights.vector_view(@prefix + suffix)
        end

        def tensor(suffix : String) : View
          @weights.tensor_view(@weights.tensor(@prefix + suffix))
        end
      end

      private class ExpertStaging
        private class CopyWorker
          @jobs = Channel(Proc(View)).new
          @results = Channel(View | Exception).new(1)

          def initialize(name : String)
            @worker = Fiber::ExecutionContext::Isolated.new(name) do
              while job = @jobs.receive?
                result = begin
                  job.call
                rescue ex
                  ex
                end
                @results.send(result)
              end
            end
          end

          def start(&job : -> View) : Nil
            @jobs.send(job)
          end

          def finish : View
            result = @results.receive
            raise result if result.is_a?(Exception)
            result
          end

          def close : Nil
            @jobs.close
            @worker.join
          end
        end

        @arena : ML::MetalBuffer
        @control : ML::MetalBuffer
        @bytes : StaticArray(Int32, 3)
        @stride : Int64
        @group_offset : Int64
        @group_capacity : Int64
        @group_count = 0
        @gate_worker : CopyWorker? = nil
        @up_worker : CopyWorker? = nil

        def initialize(@weights : MappedWeights, @pread : Bool, slots : Int32)
          @top_k = @weights.moe.top_k
          @experts = @weights.moe.experts
          first = @weights.moe.weight_infos(@weights.gguf, 0)
          @bytes = StaticArray[first[2], first[3], first[4]].map { |info| (info.data_bytes // @experts).to_i32 }
          @stride = @top_k.to_i64 * sizeof(UInt32) * slots
          @group_offset = @stride * 3
          @group_capacity = slots >= 16 && !@pread ? @stride * EXPERT_GROUP_DESCRIPTOR_WORDS : 0_i64
          @arena = ML::MetalBuffer.new(@bytes.sum.to_i64 * Math.min(@experts, @top_k * slots))
          @control = begin
            ML::MetalBuffer.new(@group_offset + @group_capacity)
          rescue ex
            @arena.release
            raise ex
          end
          if @group_capacity > 0
            begin
              @gate_worker = CopyWorker.new("qwen4-stage-gate")
              @up_worker = CopyWorker.new("qwen4-stage-up")
            rescue ex
              close
              raise ex
            end
          end
        end

        def route(*, compact : Bool = false) : Moe::Route
          Moe::Route.new(View.new(@control, compact ? @stride * 2 : 0_i64, @stride),
            View.new(@control, @stride, @stride))
        end

        def grouped_descriptors : {View, Int32}?
          return if @group_count == 0
          {View.new(@control, @group_offset,
            @group_count.to_i64 * EXPERT_GROUP_DESCRIPTOR_WORDS * sizeof(UInt32)), @group_count}
        end

        def close : Nil
          @gate_worker.try &.close
          @up_worker.try &.close
          @control.release
          @arena.release
        end

        def pack(layer : Int32, slots : Int32) : {Moe::Weights, Int32}
          infos = @weights.moe.weight_infos(@weights.gguf, layer)
          router = @weights.tensor_view(infos[0])
          shared_router = @weights.tensor_view(infos[1])
          shared_gate = @weights.tensor_view(infos[5])
          shared_up = @weights.tensor_view(infos[6])
          shared_down = @weights.tensor_view(infos[7])

          ids = compact_ids(slots)
          if slots >= 16 && !@pread
            build_grouped_descriptors(slots, ids.size)
          else
            @group_count = 0
          end
          up_offset = @bytes[0].to_i64 * ids.size
          down_offset = up_offset + @bytes[1].to_i64 * ids.size
          # Wide mmap batches copy into disjoint ranges using the same two
          # workers for every layer to bound Darwin's thread semaphore use.
          if slots >= 16 && (gate_worker = @gate_worker)
            up_worker = @up_worker.not_nil!
            gate_worker.start { pack_tensor(infos[2], ids, @bytes[0], 0_i64) }
            begin
              up_worker.start { pack_tensor(infos[3], ids, @bytes[1], up_offset) }
              begin
                down = pack_tensor(infos[4], ids, @bytes[2], down_offset)
              ensure
                up = up_worker.finish
              end
            ensure
              gate = gate_worker.finish
            end
          else
            gate = pack_tensor(infos[2], ids, @bytes[0], 0_i64)
            up = pack_tensor(infos[3], ids, @bytes[1], up_offset)
            down = pack_tensor(infos[4], ids, @bytes[2], down_offset)
          end
          {Moe::Weights.new(router, shared_router, gate.not_nil!, up.not_nil!, down, shared_gate, shared_up, shared_down), ids.size}
        end

        private def build_grouped_descriptors(slots : Int32, experts : Int32) : Nil
          routes = slots * @top_k
          ids = Slice.new((@control.contents.as(UInt8*) + @stride * 2).as(UInt32*), routes)
          descriptors = [] of UInt32
          buckets = Array(Array(UInt32)).new(experts) { [] of UInt32 }
          ids.each_with_index do |id, route|
            raise IO::Error.new("Invalid compact Qwen4 expert ID") if id >= experts
            buckets[id] << route.to_u32
          end
          buckets.each_with_index do |matching, expert|
            first = 0
            while first < matching.size
              count = Math.min(EXPERT_GROUP_MAX_ROUTES, matching.size - first)
              descriptors << expert.to_u32
              descriptors << count.to_u32
              count.times do |index|
                descriptors << matching[first + index]
              end
              (EXPERT_GROUP_MAX_ROUTES - count).times { descriptors << 0_u32 }
              first += count
            end
          end
          unless descriptors.size % EXPERT_GROUP_DESCRIPTOR_WORDS == 0 &&
                 descriptors.size.to_i64 * sizeof(UInt32) <= @group_capacity
            raise IO::Error.new("Grouped Qwen4 descriptors do not partition the routes")
          end
          destination = @control.contents.as(UInt32*) + @group_offset // sizeof(UInt32)
          descriptors.each_with_index { |word, index| destination[index] = word }
          @group_count = descriptors.size // EXPERT_GROUP_DESCRIPTOR_WORDS
        end

        private def compact_ids(slots : Int32) : Array(UInt32)
          original = @control.contents.as(UInt32*)
          remapped = (@control.contents.as(UInt8*) + @stride * 2).as(UInt32*)
          index = Slice(Int32).new(@experts, -1)
          unique = Array(UInt32).new(Math.min(@experts, @top_k * slots))
          slots.times do |slot|
            base = slot * @top_k
            ids = Slice.new(original + base, @top_k)
            ids.each_with_index do |id, rank|
              if id >= @experts || ids[0, rank].includes?(id)
                raise IO::Error.new("Invalid Qwen4 expert IDs from the Metal router")
              end
              packed = index[id]
              if packed == -1
                packed = unique.size
                index[id] = packed
                unique << id
              end
              remapped[base + rank] = packed.to_u32
            end
          end
          unique
        end

        private def pack_tensor(info : TensorInfo, ids : Array(UInt32), bytes : Int32, offset : Int64) : View
          ids.each_with_index do |id, rank|
            destination = Bytes.new(@arena.contents.as(UInt8*) + offset + rank.to_i64 * bytes, bytes)
            @weights.copy_expert(info, id, destination, pread: @pread)
          end
          View.new(@arena, offset, bytes.to_i64 * ids.size)
        end
      end

      @layers = [] of Layer
      @buffers = [] of ML::MetalBuffer
      @staging : ExpertStaging? = nil
      @resident_moe = [] of Moe::Weights?
      @ple : Ple? = nil
      @closed = false
      @greedy_head : GreedyHead? = nil
      @strict_argmax : StrictArgmax? = nil
      @reduce_greedy_on_gpu : Bool
      @captured_rows = 0
      @logits_at : Int32? = nil

      @activation : Activation
      @mixing : Mhc
      @block : View
      @scratch : View
      @logits : View

      def initialize(@weights : MappedWeights, configs : Array(Config), capacity : Int32, @width : Int32,
                     @streams : Int32, rank : Int32, eps : Float32, @vocab : Int32,
                     @ple_layer : Int32, @ple_elements : Int32, ple_taps : Int32, ple_ngram : Int32,
                     *, resident : Bool, staging_pread : Bool, @prefill_batch : Int32, mtp : Bool = false, @fast_prefill : Bool = false, kv_f16 : Bool = false,
                     batched_sparse : Bool = false)
        max_prefill_batch = Graph.max_prefill_batch(resident, mtp, fast_prefill: @fast_prefill)
        unless @prefill_batch.in?(1..max_prefill_batch)
          raise ArgumentError.new("Qwen4 Metal prefill batch must be 1..#{max_prefill_batch} for this mode")
        end
        if mtp && !(resident && @prefill_batch >= 2 && @weights.tensor("output.weight").type == TensorType::Q6_K)
          raise ArgumentError.new("Qwen4 MTP requires resident weights, batch width of at least two, and a Q6_K output head")
        end
        @mixing = Mhc.new(@width, @streams, rank, eps)
        @reduce_greedy_on_gpu = resident
        @batch_ple_verify = mtp && @ple_elements == 2048 && @width == 2048 && @streams == 4 &&
                            @weights.tensor("blk.#{@ple_layer}.ple_key.weight").type.bf16? &&
                            @weights.tensor("blk.#{@ple_layer}.ple_value.weight").type.bf16?
        @activation, @block, @logits, @scratch = begin
          if mtp
            @greedy_head = GreedyHead.new(@width, @vocab, 2)
          end
          configs.each do |config|
            @layers << case config
            when Recurrent::Config then RecurrentBlock.new(config)
            when AttentionConfig
              # MTP graphs do not support session transfer. Dense-only ones
              # have no consumer for the sparse index for their lifetime.
              AttentionBlock.new(config, capacity, fast_prefill: @fast_prefill, kv_f16: kv_f16,
                batched_sparse: batched_sparse, skip_dense_index: mtp)
            else raise ArgumentError.new("Invalid Qwen4 Metal layer")
            end
          end
          ple = Ple.new(@width, @streams, @ple_elements, ple_taps, ple_ngram, eps,
            @weights.tensor("blk.#{@ple_layer}.ple_conv1d.weight"))
          @ple = ple
          if resident
            @resident_moe = Array(Moe::Weights?).new(configs.size, nil)
          else
            @staging = ExpertStaging.new(@weights, staging_pread, @prefill_batch)
          end

          hidden_bytes = @width.to_i64 * sizeof(Float32)
          scratch_bytes = Math.max(@layers.max_of { |layer| layer.workspace_bytes(@prefill_batch) },
            @weights.moe.workspace_bytes(@prefill_batch))
          ple_slots = @fast_prefill ? @prefill_batch : (@batch_ple_verify ? 2 : 1)
          ple_workspace_bytes = ple.workspace_bytes(ple_slots)
          scratch_bytes = Math.max(scratch_bytes, Math.max(@mixing.workspace_bytes(@prefill_batch), ple_workspace_bytes))
          activation = Activation.new(
            allocate(hidden_bytes * @streams * @prefill_batch, ML::StorageMode::Shared),
            allocate(hidden_bytes * @streams * @prefill_batch, ML::StorageMode::Private),
            allocate(hidden_bytes * @prefill_batch, ML::StorageMode::Private),
            allocate(@streams.to_i64 * sizeof(Float32) * @prefill_batch, ML::StorageMode::Private),
            allocate(@ple_elements.to_i64 * sizeof(Float32) * @prefill_batch, ML::StorageMode::Shared),
          )
          {
            activation,
            allocate(hidden_bytes * @prefill_batch, ML::StorageMode::Private),
            allocate(@vocab.to_i64 * sizeof(Float32), ML::StorageMode::Shared),
            allocate(scratch_bytes, ML::StorageMode::Private),
          }
        rescue ex
          close
          raise ex
        end
      end

      def close : Nil
        return if @closed
        @closed = true
        @layers.each(&.close)
        @staging.try &.close
        @ple.try &.close
        @greedy_head.try &.close
        @strict_argmax.try &.close
        @buffers.each(&.release)
      end

      def transfer_session(snapshot : SessionSnapshot, count : Int32, *, start : Int32 = 0, restore_state : Bool = true) : Nil
        raise IO::Error.new("Qwen4 graph is closed") if @closed
        unless snapshot.restoring? || @logits_at == count
          raise ArgumentError.new("Qwen4 session snapshot requires logits at its last position")
        end
        snapshot.transfer(@logits.buffer, @logits.offset, @vocab.to_i64 * sizeof(Float32), restore_buffer: restore_state)
        @layers.each do |layer|
          case layer
          when AttentionBlock then layer.transfer_session(snapshot, count, start, restore_state)
          when RecurrentBlock then layer.transfer_session(snapshot, restore_state)
          end
        end
        @ple.not_nil!.transfer_session(snapshot, count, restore_state)
        @logits_at = count if snapshot.restoring? && restore_state
      end

      def current_greedy_id : Int32
        raise IO::Error.new("Qwen4 Metal graph is closed") if @closed
        raise IO::Error.new("Qwen4 has no current logits") unless @logits_at
        contents = @logits.buffer.contents
        raise IO::Error.new("Qwen4 Shared logits buffer has no CPU contents") if contents.null?
        # The command has completed and the backing view never leaves this call.
        Decoder.greedy(Slice.new(contents.as(Float32*), @vocab))
      end

      def session_logits : Array(Float32)
        @logits.buffer.read(@vocab)
      end

      def advance_greedy(embeddings : Indexable(Array(Float32)), ple_embeddings : Indexable(Array(Float32)),
                         position : Int32) : Int32
        raise IO::Error.new("Qwen4 Metal graph is closed") if @closed
        reduction = (@strict_argmax ||= StrictArgmax.new(@vocab)) if @reduce_greedy_on_gpu
        advance(embeddings, ple_embeddings, position, true, copy_logits: false, reduce_logits: reduction)
        reduction ? reduction.read : current_greedy_id
      end

      def advance(embeddings : Indexable(Array(Float32)), ple_embeddings : Indexable(Array(Float32)),
                  position : Int32, logits : Bool, *, capture : Bool = false, greedy : Bool = false,
                  verify : Bool = false, copy_logits : Bool = true, reduce_logits : StrictArgmax? = nil) : Array(Float32)?
        raise IO::Error.new("Qwen4 Metal graph is closed") if @closed
        slots = embeddings.size
        if ((capture || greedy) && !@greedy_head) ||
           (greedy && (logits || slots > 2)) || (verify && !(greedy && slots == 2))
          raise ArgumentError.new("Invalid Qwen4 MTP graph advance")
        end
        if reduce_logits && (!logits || copy_logits || slots != 1 || @staging)
          raise ArgumentError.new("Invalid Qwen4 GPU greedy advance")
        end
        @captured_rows = 0
        write_inputs(embeddings, ple_embeddings, slots)
        advance_prepared(position, slots, logits, capture, greedy, verify, copy_logits, reduce_logits)
      end

      def advance_wide_prefill(tokens : Indexable(Int32), packed_ple : WidePle, position : Int32,
                               logits : Bool, *, capture : Bool = false,
                               previous : Int32? = nil, previous_previous : Int32? = nil) : Array(Float32)?
        raise IO::Error.new("Qwen4 Metal graph is closed") if @closed
        slots = tokens.size
        ple_bytes = @ple_elements // TensorType::IQ4_NL.block_elements * TensorType::IQ4_NL.block_bytes
        valid_ple = case packed_ple
                    when Bytes then packed_ple.size == slots * ple_bytes
                    else            packed_ple.head_dim * packed_ple.heads == @ple_elements
                    end
        unless @fast_prefill && !@staging && slots == MAX_FAST_PREFILL_BATCH && slots <= @prefill_batch &&
               valid_ple && (!capture || @greedy_head)
          raise ArgumentError.new("Invalid Qwen4 wide prefill inputs")
        end
        @captured_rows = 0
        write_wide_prefill_inputs(tokens, packed_ple, ple_bytes, previous, previous_previous)
        advance_prepared(position, slots, logits, capture, false, false, true, nil)
      end

      private def advance_prepared(position : Int32, slots : Int32, logits : Bool, capture : Bool,
                                   greedy : Bool, verify : Bool, copy_logits : Bool,
                                   reduce_logits : StrictArgmax?) : Array(Float32)?
        if staging = @staging
          @layers.each_with_index do |layer, index|
            @weights.encode { |encoder| encode_layer(encoder, layer, index, position, slots, staging) }
            bound, experts = staging.pack(index, slots)
            @weights.encode do |encoder|
              route = staging.route(compact: true)
              if groups = staging.grouped_descriptors
                @weights.moe.encode(encoder, bound, @activation.mixed, @block, @scratch, slots,
                  compact_route: route, compact_experts: experts,
                  compact_groups: groups[0], compact_group_count: groups[1])
              else
                @weights.moe.encode(encoder, bound, @activation.mixed, @block, @scratch, slots,
                  compact_route: route, compact_experts: experts)
              end
              streams, temporary = layer_views(index)
              combine(encoder, temporary, streams, slots)
            end
          end
          @weights.encode { |encoder| encode_head(encoder, slots - 1) } if logits
        else
          @weights.encode do |encoder|
            state_only_tail = @fast_prefill && slots >= BatchProjection::FAST_PREFILL_MIN_TOKENS &&
                              !logits && !capture && !greedy
            last_row_only = @fast_prefill && slots == MAX_FAST_PREFILL_BATCH && logits && !capture && !greedy && !verify
            encode_resident(encoder, position, slots, logits, greedy: greedy, verify: verify,
              state_only_tail: state_only_tail, last_row_only: last_row_only)
            reduce_logits.try &.encode(encoder, @logits)
          end
        end
        @captured_rows = slots if capture
        @logits_at = logits ? position + slots : nil
        @logits.buffer.read(@vocab) if logits && copy_logits
      end

      # Deferred inputs are written after CPU encoding but before target submission.
      def verify_draft(position : Int32, *, capture : Bool,
                       &inputs : -> {Array(Array(Float32)), Array(Array(Float32)), Int32}) : Nil
        raise IO::Error.new("Qwen4 Metal graph is closed") if @closed
        if @staging || !@greedy_head || @prefill_batch < 2
          raise ArgumentError.new("Qwen4 draft verification requires a resident MTP graph")
        end
        @captured_rows = 0
        @logits_at = nil
        fill = ->(_command : ML::Metal::CommandBuffer) do
          embeddings, ple_embeddings, proposal = inputs.call
          @greedy_head.not_nil!.prime_verification(proposal)
          write_inputs(embeddings, ple_embeddings, 2)
        end
        @weights.encode(after: fill) do |encoder|
          encode_resident(encoder, position, 2, false, greedy: true, verify: true)
        end
        @captured_rows = 2 if capture
      end

      private def write_inputs(embeddings : Indexable(Array(Float32)), ple_embeddings : Indexable(Array(Float32)),
                               slots : Int32) : Nil
        unless slots.in?(1..@prefill_batch) && slots == embeddings.size && slots == ple_embeddings.size &&
               embeddings.all? { |embedding| embedding.size == @width } &&
               ple_embeddings.all? { |embedding| embedding.size == @ple_elements }
          raise ArgumentError.new("Invalid Qwen4 Metal graph embedding dimensions")
        end
        slots.times do |slot|
          embedding = embeddings[slot]
          destination = @activation.primary.buffer.contents.as(Float32*) + slot * @streams * @width
          @streams.times { |stream| (destination + stream * @width).copy_from(embedding.to_unsafe, @width) }
          ple_destination = @activation.ple.buffer.contents.as(Float32*) + slot * @ple_elements
          ple_destination.copy_from(ple_embeddings[slot].to_unsafe, @ple_elements)
        end
      end

      private WIDE_PREFILL_INPUT_WORKERS = 4

      private def write_wide_prefill_inputs(tokens : Indexable(Int32), packed_ple : WidePle, ple_bytes : Int32,
                                            previous : Int32?, previous_previous : Int32?) : Nil
        primary = @activation.primary.buffer.contents.as(Float32*)
        ple = @activation.ple.buffer.contents.as(Float32*)
        rows_per_worker = tokens.size // WIDE_PREFILL_INPUT_WORKERS
        workers = Array(Fiber::ExecutionContext::Isolated).new(WIDE_PREFILL_INPUT_WORKERS - 1)
        failure = nil.as(Exception?)
        begin
          (1...WIDE_PREFILL_INPUT_WORKERS).each do |worker_index|
            start = tokens.size * worker_index // WIDE_PREFILL_INPUT_WORKERS
            finish = tokens.size * (worker_index + 1) // WIDE_PREFILL_INPUT_WORKERS
            workers << Fiber::ExecutionContext::Isolated.new("qwen4-wide-prefill-input") do
              write_wide_prefill_rows(tokens, packed_ple, ple_bytes, primary, ple, start, finish - start,
                previous, previous_previous)
            end
          end
          write_wide_prefill_rows(tokens, packed_ple, ple_bytes, primary, ple, 0, rows_per_worker,
            previous, previous_previous)
        ensure
          # Every worker owns disjoint token rows. Join before Metal submission,
          # including on failure, so no worker can outlive these shared buffers.
          workers.each do |worker|
            begin
              worker.wait
            rescue ex
              failure ||= ex
            end
          end
        end
        raise failure if failure
      end

      private def write_wide_prefill_rows(tokens : Indexable(Int32), packed_ple : WidePle, ple_bytes : Int32,
                                          primary : Float32*, ple : Float32*, start : Int32, count : Int32,
                                          previous : Int32?, previous_previous : Int32?) : Nil
        (start...(start + count)).each do |slot|
          destination = primary + slot * @streams * @width
          @weights.write_mapped_embedding(tokens[slot], Slice.new(destination, @width))
          (1...@streams).each { |stream| (destination + stream * @width).copy_from(destination, @width) }
          ple_row = ple + slot * @ple_elements
          if packed_ple.is_a?(Bytes)
            packed = packed_ple[slot * ple_bytes, ple_bytes]
            Dequant.dequantize_iq4_nl_into(packed, Slice.new(ple_row, @ple_elements))
          else
            preceding = slot == 0 ? previous : tokens[slot - 1]
            earlier = slot == 0 ? previous_previous : (slot == 1 ? previous : tokens[slot - 2])
            packed_ple.each_row(tokens[slot], preceding, earlier) do |row|
              Dequant.dequantize_iq4_nl_into(row, Slice.new(ple_row, packed_ple.head_dim))
              ple_row += packed_ple.head_dim
            end
          end
        end
      end

      private def encode_resident(encoder : ML::Metal::ComputeEncoder, position : Int32, slots : Int32,
                                  logits : Bool, *, greedy : Bool, verify : Bool, state_only_tail : Bool = false,
                                  last_row_only : Bool = false) : Nil
        @layers.each_with_index do |layer, index|
          last_layer = index == @layers.size - 1
          encode_layer(encoder, layer, index, position, slots, nil, verify: verify,
            state_only: state_only_tail && last_layer, last_row_only: last_row_only && last_layer)
        end
        if greedy
          encode_greedy_head(encoder, slots, verifying: verify)
        elsif logits
          encode_head(encoder, slots - 1)
        end
      end

      def greedy_id(slot : Int32) : Int32
        @greedy_head.not_nil!.read(slot)
      end

      def accepted_draft_next_id : Int32
        head = @greedy_head.not_nil!
        return head.read(1) unless head.verification_rejected?

        # A score mismatch across pipeline specializations cannot change the
        # result: recompute the possibly incomplete second row if it is needed.
        @weights.encode do |encoder|
          weights = LayerWeights.new(@weights, encoder, "").tensor("output.weight")
          head.encode(encoder, weights, row(@activation.mixed, 1, @width), 1)
        end
        head.read(0)
      end

      # The draft must finish reading this view before the next target submission.
      def captured_streams(slot : Int32, rows : Int32 = 1) : View
        unless !@closed && slot >= 0 && rows.in?(1..(@captured_rows - slot))
          raise ArgumentError.new("Qwen4 captured residual rows are out of bounds")
        end
        stride = @width.to_i64 * @streams * sizeof(Float32)
        source = @activation.secondary
        View.new(source.buffer, source.offset + slot * stride, rows * stride)
      end

      def resolve_verification(position : Int32, accepted : Bool) : Nil
        @layers.each do |layer|
          case layer
          when RecurrentBlock then layer.resolve_verification(accepted)
          when AttentionBlock then layer.discard_last(position + 1) unless accepted
          end
        end
      end

      private def encode_layer(encoder : ML::Metal::ComputeEncoder, layer : Layer,
                               index : Int32, position : Int32, slots : Int32,
                               staging : ExpertStaging?, *, verify : Bool = false, state_only : Bool = false,
                               last_row_only : Bool = false) : Nil
        weights = LayerWeights.new(@weights, encoder, "blk.#{index}.")
        streams, temporary = layer_views(index)
        if index == @ple_layer
          ple = @ple.not_nil!
          channels = @width * @streams
          if (verify && @batch_ple_verify && slots == 2) || (@fast_prefill && slots >= BatchProjection::FAST_PREFILL_MIN_TOKENS)
            ple.encode_batch(encoder, weights, row(@activation.ple, 0, @ple_elements * slots),
              row(temporary, 0, channels * slots), row(streams, 0, channels * slots), @scratch, position, slots)
          else
            slots.times do |slot|
              ple.encode(encoder, weights, row(@activation.ple, slot, @ple_elements), row(temporary, slot, channels),
                row(streams, slot, channels), @scratch, position + slot)
            end
          end
        end

        mixed, inject = @activation.mixed, @activation.inject
        @mixing.encode_pre_batch(encoder, weights, "hc_attn", streams, mixed, inject, @scratch, slots, fuse_up_mix: verify)
        case layer
        when RecurrentBlock
          layer.encode_batch(encoder, weights, mixed, @block, @scratch, @width, slots, verify: verify)
        when AttentionBlock
          if state_only
            layer.encode_cache_batch(encoder, weights, mixed, @scratch, position, slots)
          else
            layer.encode_batch(encoder, weights, mixed, @block, @scratch, position, slots)
          end
        end
        # The last layer's FFN has no persistent state. Cache seeding still
        # processes every row, including the rows that complete sparse pools.
        return if state_only

        combine(encoder, streams, temporary, slots)
        @mixing.encode_pre_batch(encoder, weights, "hc_ffn", temporary, mixed, inject, @scratch, slots, fuse_up_mix: verify)
        if staging
          @weights.moe.encode_router(encoder, weights.tensor("ffn_gate_inp.weight"), mixed, @scratch, staging.route, slots)
        else
          # The resident views borrow the backbone buffer for the graph's lifetime.
          bound = @resident_moe[index] ||= @weights.moe.bind_weights(@weights.gguf, index) do |info|
            @weights.tensor_view(info)
          end
          if verify && slots == 2 && @width == 2048 && @streams == 4
            @weights.moe.encode(encoder, bound, mixed, streams, @scratch, slots, residual: {temporary, inject})
          else
            @weights.moe.encode(encoder, bound, mixed, @block, @scratch, slots, last_row_only: last_row_only)
            if last_row_only
              slot = slots - 1
              channels = @width * @streams
              @mixing.encode_combine(encoder, row(temporary, slot, channels), row(@block, slot, @width),
                row(inject, slot, @streams), row(streams, slot, channels), 1)
            else
              combine(encoder, temporary, streams, slots)
            end
          end
        end
      end

      private def combine(encoder : ML::Metal::ComputeEncoder, streams : View, output : View, slots : Int32) : Nil
        @mixing.encode_combine(encoder, streams, @block, @activation.inject, output, slots)
      end

      private def encode_head(encoder : ML::Metal::ComputeEncoder, slot : Int32) : Nil
        head = LayerWeights.new(@weights, encoder, "")
        mixed = mix_head(encoder, head, slot)
        head.project("output.weight", mixed, @logits, @width, @vocab)
      end

      private def encode_greedy_head(encoder : ML::Metal::ComputeEncoder, slots : Int32, *, verifying : Bool) : Nil
        head = LayerWeights.new(@weights, encoder, "")
        slots.times { |slot| mix_head(encoder, head, slot) }
        @greedy_head.not_nil!.encode(encoder, head.tensor("output.weight"), @activation.mixed, slots, verifying: verifying)
      end

      private def mix_head(encoder : ML::Metal::ComputeEncoder, head : LayerWeights, slot : Int32) : View
        mixed = row(@activation.mixed, slot, @width)
        @mixing.encode_pre(encoder, head, "output_hc", row(@activation.secondary, slot, @width * @streams),
          mixed, row(@activation.inject, slot, @streams), @scratch, merged: false)
        mixed
      end

      # Before PLE the residual occupies primary. At the PLE layer, write
      # the transformed residual to secondary and keep it there thereafter.
      private def layer_views(layer : Int32) : {View, View}
        layer < @ple_layer ? {@activation.primary, @activation.secondary} : {@activation.secondary, @activation.primary}
      end

      private def row(view : View, index : Int32, elements : Int32) : View
        bytes = elements.to_i64 * sizeof(Float32)
        View.new(view.buffer, view.offset + bytes * index, bytes)
      end

      private def allocate(bytes : Int64, mode : ML::StorageMode) : View
        buffer = ML::MetalBuffer.new(bytes, mode)
        @buffers << buffer
        View.new(buffer)
      end
    end
  end
{% end %}
