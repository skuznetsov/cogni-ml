// Standalone benchmark only. The ordinary Metal bridge owns encoder teardown.
#import <Metal/Metal.h>

struct TreeSamples {
    id<MTLCounterSampleBuffer> samples;
    MTLTimestamp cpu, gpu;
    NSUInteger capacity;
};

extern "C" void *tree_samples_new(void *command, uint32_t passes) {
    @autoreleasepool {
        id<MTLDevice> device = ((__bridge id<MTLCommandBuffer>)command).device;
        if (![device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) return nullptr;
        MTLCounterSampleBufferDescriptor *desc = [MTLCounterSampleBufferDescriptor new];
        for (id<MTLCounterSet> set in device.counterSets) {
            if ([set.name isEqualToString:MTLCommonCounterSetTimestamp]) {
                desc.counterSet = set;
                break;
            }
        }
        if (!desc.counterSet) return nullptr;
        desc.storageMode = MTLStorageModeShared;
        desc.sampleCount = 2 * passes;
        NSError *error = nil;
        id<MTLCounterSampleBuffer> buffer = [device newCounterSampleBufferWithDescriptor:desc error:&error];
        if (!buffer) {
            NSLog(@"Cannot allocate Metal timestamps: %@", error);
            return nullptr;
        }
        auto *trace = new TreeSamples{buffer, 0, 0, passes};
        [device sampleTimestamps:&trace->cpu gpuTimestamp:&trace->gpu];
        return trace;
    }
}

extern "C" void *tree_sample_encoder(TreeSamples *trace, void *command, uint32_t index) {
    @autoreleasepool {
        if (!trace || index >= trace->capacity) return nullptr;
        id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)command;
        MTLComputePassDescriptor *desc = [MTLComputePassDescriptor computePassDescriptor];
        desc.dispatchType = MTLDispatchTypeConcurrent;
        auto attachment = desc.sampleBufferAttachments[0];
        attachment.sampleBuffer = trace->samples;
        attachment.startOfEncoderSampleIndex = 2 * index;
        attachment.endOfEncoderSampleIndex = 2 * index + 1;
        return (__bridge_retained void *)[cmd computeCommandEncoderWithDescriptor:desc];
    }
}

// Calibrate over the entire command, never synchronize between dispatches.
extern "C" double tree_sample_times(TreeSamples *trace, uint64_t *ticks, uint32_t count) {
    @autoreleasepool {
        if (!trace || count != trace->capacity) return 0;
        MTLTimestamp cpu, gpu;
        [trace->samples.device sampleTimestamps:&cpu gpuTimestamp:&gpu];
        if (cpu <= trace->cpu || gpu <= trace->gpu) return 0;
        // Metal's CPU timestamps are already in nanoseconds, not mach ticks.
        double ns = double(cpu - trace->cpu) / double(gpu - trace->gpu);
        NSData *data = [trace->samples resolveCounterRange:NSMakeRange(0, 2 * count)];
        if (data.length != 2 * count * sizeof(MTLCounterResultTimestamp)) return 0;
        auto stamps = static_cast<const MTLCounterResultTimestamp *>(data.bytes);
        for (uint32_t i = 0; i < count; ++i) {
            auto begin = stamps[2*i].timestamp, end = stamps[2*i+1].timestamp;
            if (!begin || end == MTLCounterErrorValue || end <= begin) return 0;
            // Preserve intervals: zeroing symmetric scratch can overlap the
            // independent motion check. The named-pass validator checks order.
            ticks[2*i] = begin;
            ticks[2*i+1] = end;
        }
        return ns;
    }
}

extern "C" void tree_samples_delete(TreeSamples *trace) {
    delete trace;
}
