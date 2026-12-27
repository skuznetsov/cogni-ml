// Linked only by the standalone Dory2 profilers. Each sample pair
// brackets one serial compute pass.
#import <Metal/Metal.h>

// Paired clock anchors for converting elapsed GPU ticks to CPU nanoseconds.
extern "C" void dory_profile_clock(void *device, uint64_t *cpu, uint64_t *gpu) {
    id<MTLDevice> metal = (__bridge id<MTLDevice>)device;
    [metal sampleTimestamps:cpu gpuTimestamp:gpu];
}

extern "C" void *dory_profile_create(void *device, uint32_t capacity) {
    @autoreleasepool {
        id<MTLDevice> gpu = (__bridge id<MTLDevice>)device;
        if (![gpu supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) return nullptr;
        for (id<MTLCounterSet> set in gpu.counterSets) {
            if (![set.name isEqualToString:MTLCommonCounterSetTimestamp]) continue;
            MTLCounterSampleBufferDescriptor *desc = [MTLCounterSampleBufferDescriptor new];
            desc.counterSet = set;
            desc.storageMode = MTLStorageModeShared;
            desc.sampleCount = 2 * capacity;
            NSError *error = nil;
            id<MTLCounterSampleBuffer> buffer = [gpu newCounterSampleBufferWithDescriptor:desc error:&error];
            if (!buffer) NSLog(@"Dory2 GPU counters: %@", error);
            return (__bridge_retained void *)buffer;
        }
        return nullptr;
    }
}

extern "C" void dory_profile_release(void *samples) {
    id<MTLCounterSampleBuffer> buffer = (__bridge_transfer id<MTLCounterSampleBuffer>)samples;
    (void)buffer;
}

extern "C" void *dory_profile_encoder(void *command, void *samples, uint32_t index) {
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)command;
        id<MTLCounterSampleBuffer> buffer = (__bridge id<MTLCounterSampleBuffer>)samples;
        if (index >= buffer.sampleCount / 2) return nullptr;
        MTLComputePassDescriptor *pass = [MTLComputePassDescriptor computePassDescriptor];
        MTLComputePassSampleBufferAttachmentDescriptor *slot = pass.sampleBufferAttachments[0];
        slot.sampleBuffer = buffer;
        slot.startOfEncoderSampleIndex = 2 * index;
        slot.endOfEncoderSampleIndex = 2 * index + 1;
        return (__bridge_retained void *)[cmd computeCommandEncoderWithDescriptor:pass];
    }
}

extern "C" int dory_profile_resolve(void *samples, uint32_t count, uint64_t *ticks) {
    @autoreleasepool {
        id<MTLCounterSampleBuffer> buffer = (__bridge id<MTLCounterSampleBuffer>)samples;
        if (count == 0 || count > buffer.sampleCount / 2) return 0;
        NSData *data = [buffer resolveCounterRange:NSMakeRange(0, 2 * count)];
        if (data.length != 2 * count * sizeof(MTLCounterResultTimestamp)) return 0;
        const auto *ts = static_cast<const MTLCounterResultTimestamp *>(data.bytes);
        for (uint32_t i = 0; i < count; ++i) {
            uint64_t start = ts[2 * i].timestamp, end = ts[2 * i + 1].timestamp;
            if (!start || end == MTLCounterErrorValue || end <= start) return 0;
            ticks[i] = end - start;
        }
        return 1;
    }
}
