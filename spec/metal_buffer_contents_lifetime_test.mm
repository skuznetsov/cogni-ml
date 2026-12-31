// CPU only. Link the ARC bridge, Metal and Foundation. No device is created.
#import <Foundation/Foundation.h>
#include <cstdint>
#include <cstdio>

extern "C" void* gs_buffer_contents(void*);
extern "C" void gs_release_buffer(void*);

@interface SharedBufferFake : NSObject {
    uint8_t byte;
}
- (void*)contents;
@end

@implementation SharedBufferFake
- (void*)contents { return &byte; }
@end

int main() {
    @autoreleasepool {
        SharedBufferFake* owner = [SharedBufferFake new];
        __weak SharedBufferFake* witness = owner;
        void* handle = (__bridge_retained void*)owner;
        owner = nil;
        auto* bytes = static_cast<uint8_t*>(gs_buffer_contents(handle));
        if (!bytes) return 1;
        *bytes = 0x5a;
        auto* again = static_cast<uint8_t*>(gs_buffer_contents(handle));
        if (again != bytes || *again != 0x5a) return 2;
        gs_release_buffer(handle);
        // A native caller may never drain an outer autorelease pool.
        if (witness != nil) {
            std::fprintf(stderr, "contents retained the released buffer\n");
            return 3;
        }
    }
    return 0;
}
