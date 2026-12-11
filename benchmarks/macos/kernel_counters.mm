#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cmath>
#include <cstdint>
#include <limits>

namespace {

enum SamplingMethod : int32_t { Unavailable = 0, DispatchBoundary = 1, IsolatedEncoder = 2 };

NSString *set_key(NSString *name) {
    if ([name isEqualToString:MTLCommonCounterSetTimestamp]) return @"timestamp";
    if ([name isEqualToString:MTLCommonCounterSetStatistic]) return @"statistic";
    if ([name isEqualToString:MTLCommonCounterSetStageUtilization]) return @"stageUtilization";
    return nil;
}

NSUInteger samples_per_buffer(NSString *key) {
    constexpr NSUInteger bufferBytes = 32 * 1024;
    if ([key isEqualToString:@"timestamp"]) return bufferBytes / sizeof(MTLCounterResultTimestamp);
    if ([key isEqualToString:@"statistic"]) return bufferBytes / sizeof(MTLCounterResultStatistic);
    return bufferBytes / sizeof(MTLCounterResultStageUtilization);
}

id counter_delta(uint64_t start, uint64_t end) {
    if (start == MTLCounterErrorValue || end == MTLCounterErrorValue || end < start) {
        return NSNull.null;
    }
    return @(end - start);
}

NSDictionary *counter_deltas(const MTLCounterResultStatistic &start,
                             const MTLCounterResultStatistic &end) {
#define COUNTER(field) @#field: counter_delta(start.field, end.field)
    return @{
        COUNTER(tessellationInputPatches), COUNTER(vertexInvocations),
        COUNTER(postTessellationVertexInvocations), COUNTER(clipperInvocations),
        COUNTER(clipperPrimitivesOut), COUNTER(fragmentInvocations),
        COUNTER(fragmentsPassed), COUNTER(computeKernelInvocations),
    };
#undef COUNTER
}

NSDictionary *counter_deltas(const MTLCounterResultStageUtilization &start,
                             const MTLCounterResultStageUtilization &end) {
#define COUNTER(field) @#field: counter_delta(start.field, end.field)
    return @{
        COUNTER(totalCycles), COUNTER(vertexCycles), COUNTER(tessellationCycles),
        COUNTER(postTessellationVertexCycles), COUNTER(fragmentCycles),
        COUNTER(renderTargetCycles),
    };
#undef COUNTER
}

template <class Result>
NSArray *resolve_deltas(NSData *data, NSUInteger count) {
    if (data.length != count * 2 * sizeof(Result)) return nil;
    auto *results = static_cast<const Result *>(data.bytes);
    NSMutableArray *values = [NSMutableArray arrayWithCapacity:count];
    for (NSUInteger index = 0; index < count * 2; index += 2) {
        [values addObject:counter_deltas(results[index], results[index + 1])];
    }
    return values;
}

} // namespace

@interface GSKernelCounterSession : NSObject
@property(nonatomic, strong) id<MTLDevice> device;
@property(nonatomic, strong) NSMutableDictionary<NSString *, NSArray<NSString *> *> *available;
@property(nonatomic, strong) NSMutableDictionary<NSString *, NSArray<id<MTLCounterSampleBuffer>> *> *buffers;
@property(nonatomic, strong) NSMutableDictionary<NSString *, NSString *> *errors;
@property(nonatomic, copy) NSString *infoJSON;
@property(nonatomic, copy) NSString *resultJSON;
@property(nonatomic) NSUInteger capacity;
@property(nonatomic) SamplingMethod method;
@property(nonatomic) MTLTimestamp cpuStart;
@property(nonatomic) MTLTimestamp gpuStart;
@end

@implementation GSKernelCounterSession
@end

namespace {

NSString *json_string(id object) {
    NSData *data = [NSJSONSerialization dataWithJSONObject:object options:0 error:nil];
    return data ? [[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding] : @"{}";
}

NSArray *resolve_timestamps(GSKernelCounterSession *session, NSData *data, NSUInteger count) {
    MTLTimestamp cpuEnd = 0, gpuEnd = 0;
    [session.device sampleTimestamps:&cpuEnd gpuTimestamp:&gpuEnd];
    if (session.cpuStart == 0 || session.gpuStart == 0 ||
        cpuEnd <= session.cpuStart || gpuEnd <= session.gpuStart) {
        session.errors[@"timestamp"] = @"GPU timestamp calibration failed";
        return nil;
    }
    if (data.length != count * 2 * sizeof(MTLCounterResultTimestamp)) return nil;

    // Metal gives the CPU readings in nanoseconds. Calibrate once across the
    // whole replay to convert GPU ticks on devices with another timebase.
    double nsPerTick = double(cpuEnd - session.cpuStart) / double(gpuEnd - session.gpuStart);
    auto *results = static_cast<const MTLCounterResultTimestamp *>(data.bytes);
    NSMutableArray *times = [NSMutableArray arrayWithCapacity:count];
    for (NSUInteger index = 0; index < count * 2; index += 2) {
        uint64_t start = results[index].timestamp;
        uint64_t end = results[index + 1].timestamp;
        double ns = end >= start ? double(end - start) * nsPerTick : -1.0;
        if (start == 0 || end == MTLCounterErrorValue || ns < 0.0 ||
            ns >= double(std::numeric_limits<int64_t>::max())) {
            [times addObject:NSNull.null];
        } else {
            [times addObject:@(std::llround(ns))];
        }
    }
    return times;
}

} // namespace

extern "C" void *gs_benchmark_kernel_counters_create(void *command, int32_t capacity) {
    @autoreleasepool {
        id<MTLCommandBuffer> buffer = (__bridge id<MTLCommandBuffer>)command;
        GSKernelCounterSession *session = [GSKernelCounterSession new];
        session.device = buffer.device;
        session.capacity = capacity > 0 ? NSUInteger(capacity) : 0;
        session.available = [NSMutableDictionary dictionary];
        session.buffers = [NSMutableDictionary dictionary];
        session.errors = [NSMutableDictionary dictionary];

        if ([session.device supportsCounterSampling:MTLCounterSamplingPointAtDispatchBoundary]) {
            session.method = DispatchBoundary;
        } else if ([session.device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
            session.method = IsolatedEncoder;
        }
        for (id<MTLCounterSet> set in session.device.counterSets) {
            NSMutableArray *names = [NSMutableArray array];
            for (id<MTLCounter> counter in set.counters) [names addObject:counter.name];
            session.available[set.name] = names;

            NSString *key = set_key(set.name);
            if (!key || session.method == Unavailable || session.capacity == 0) continue;
            // Apple M2 allows at most 32 KiB in one sample buffer. A
            // dispatch's two sample indices always land in the same buffer.
            NSUInteger perBuffer = samples_per_buffer(key);
            NSUInteger total = session.capacity * 2;
            NSMutableArray *buffers = [NSMutableArray array];
            for (NSUInteger offset = 0; offset < total; offset += perBuffer) {
                MTLCounterSampleBufferDescriptor *descriptor = [MTLCounterSampleBufferDescriptor new];
                descriptor.counterSet = set;
                descriptor.sampleCount = MIN(total - offset, perBuffer);
                descriptor.storageMode = MTLStorageModeShared;
                NSError *error = nil;
                id<MTLCounterSampleBuffer> samples =
                    [session.device newCounterSampleBufferWithDescriptor:descriptor error:&error];
                if (!samples) {
                    session.errors[key] = error.localizedDescription ?: @"Counter buffer allocation failed";
                    break;
                }
                [buffers addObject:samples];
            }
            if (!session.errors[key]) session.buffers[key] = buffers;
        }
        if (session.buffers.count == 0) session.method = Unavailable;

        MTLTimestamp cpuStart = 0, gpuStart = 0;
        if (session.buffers[@"timestamp"]) {
            [session.device sampleTimestamps:&cpuStart gpuTimestamp:&gpuStart];
        }
        session.cpuStart = cpuStart;
        session.gpuStart = gpuStart;
        return (__bridge_retained void *)session;
    }
}

extern "C" void gs_benchmark_kernel_counters_destroy(void *handle) {
    @autoreleasepool {
        (void)(__bridge_transfer GSKernelCounterSession *)handle;
    }
}

extern "C" const char *gs_benchmark_kernel_counters_info(void *handle) {
    @autoreleasepool {
        GSKernelCounterSession *session = (__bridge GSKernelCounterSession *)handle;
        NSString *method = @"unavailable";
        if (session.method == DispatchBoundary) method = @"dispatch_boundary";
        if (session.method == IsolatedEncoder) method = @"isolated_encoder";
        session.infoJSON = json_string(@{
            @"method": method,
            @"available_counter_sets": session.available,
            @"sampled_counter_sets": [session.buffers.allKeys sortedArrayUsingSelector:@selector(compare:)],
            @"counter_errors": session.errors,
            @"timestamp_unit": @"ns",
        });
        return session.infoJSON.UTF8String;
    }
}

extern "C" int32_t gs_benchmark_kernel_counters_method(void *handle) {
    return ((__bridge GSKernelCounterSession *)handle).method;
}

extern "C" void *gs_benchmark_kernel_stage_encoder(void *handle, void *command, int32_t slot) {
    @autoreleasepool {
        GSKernelCounterSession *session = (__bridge GSKernelCounterSession *)handle;
        if (session.method != IsolatedEncoder || slot < 0 || NSUInteger(slot) >= session.capacity) {
            return nullptr;
        }
        id<MTLCommandBuffer> buffer = (__bridge id<MTLCommandBuffer>)command;
        MTLComputePassDescriptor *descriptor = [MTLComputePassDescriptor computePassDescriptor];
        descriptor.dispatchType = MTLDispatchTypeSerial;
        NSUInteger index = 0;
        for (NSString *key in session.buffers) {
            NSUInteger perBuffer = samples_per_buffer(key);
            NSUInteger first = NSUInteger(slot) * 2;
            auto *attachment = descriptor.sampleBufferAttachments[index++];
            attachment.sampleBuffer = session.buffers[key][first / perBuffer];
            attachment.startOfEncoderSampleIndex = first % perBuffer;
            attachment.endOfEncoderSampleIndex = first % perBuffer + 1;
        }
        return (__bridge_retained void *)[buffer computeCommandEncoderWithDescriptor:descriptor];
    }
}

extern "C" void gs_benchmark_kernel_dispatch_sample(void *handle, void *encoder, int32_t index) {
    @autoreleasepool {
        GSKernelCounterSession *session = (__bridge GSKernelCounterSession *)handle;
        if (session.method != DispatchBoundary || index < 0 || NSUInteger(index) >= session.capacity * 2) {
            return;
        }
        id<MTLComputeCommandEncoder> compute = (__bridge id<MTLComputeCommandEncoder>)encoder;
        for (NSString *key in session.buffers) {
            NSUInteger perBuffer = samples_per_buffer(key);
            [compute sampleCountersInBuffer:session.buffers[key][NSUInteger(index) / perBuffer]
                             atSampleIndex:NSUInteger(index) % perBuffer
                                withBarrier:YES];
        }
    }
}

extern "C" const char *gs_benchmark_kernel_counters_resolve(void *handle, int32_t count) {
    @autoreleasepool {
        GSKernelCounterSession *session = (__bridge GSKernelCounterSession *)handle;
        NSUInteger used = MIN(NSUInteger(MAX(count, 0)), session.capacity);
        NSArray *times = nil;
        NSMutableDictionary *hardware = [NSMutableDictionary dictionary];

        // The runner waits for all replay commands before reading samples.
        for (NSString *key in session.buffers) {
            NSUInteger remaining = used * 2;
            NSMutableData *data = [NSMutableData data];
            for (id<MTLCounterSampleBuffer> buffer in session.buffers[key]) {
                if (!remaining) break;
                NSUInteger length = MIN(remaining, buffer.sampleCount);
                NSData *part = [buffer resolveCounterRange:NSMakeRange(0, length)];
                if (!part) break;
                [data appendData:part];
                remaining -= length;
            }
            NSArray *values = nil;
            if ([key isEqualToString:@"timestamp"]) {
                times = values = resolve_timestamps(session, data, used);
            } else if ([key isEqualToString:@"statistic"]) {
                hardware[key] = values = resolve_deltas<MTLCounterResultStatistic>(data, used);
            } else {
                hardware[key] = values = resolve_deltas<MTLCounterResultStageUtilization>(data, used);
            }
            if (!values && !session.errors[key]) session.errors[key] = @"Counter sample resolution failed";
        }

        if (!times) {
            NSMutableArray *empty = [NSMutableArray arrayWithCapacity:used];
            for (NSUInteger i = 0; i < used; ++i) [empty addObject:NSNull.null];
            times = empty;
        }
        session.resultJSON = json_string(@{@"gpu_ns": times, @"hardware_counters": hardware});
        return session.resultJSON.UTF8String;
    }
}
