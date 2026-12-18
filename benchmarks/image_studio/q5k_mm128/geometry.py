"""Change ownership of 8x8 output fragments in the benchmark's MM128 shader."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Axis:
    # Each store wave covers eight fragments along each axis.
    count: int
    divisor: int
    striped: bool = False

    @property
    def groups(self):
        return 8 // self.count

    @property
    def pitch(self):
        return 1 if self.striped else self.count

    @property
    def stride(self):
        return self.groups if self.striped else 1

    @property
    def origin(self):
        return f"({self.pitch}*((sgitg / {self.divisor}) % {self.groups}))"

    def fragments(self, sg):
        start = self.pitch * ((sg // self.divisor) % self.groups)
        return range(start, start + self.count * self.stride, self.stride)


# Channels, tokens. Each SIMD group owns eight products per 64-token
# wave. The second wave reuses the weights with a fixed +8 token offset.
LAYOUTS = {
    "c16_t64": (Axis(2, 1), Axis(4, 4)),
    "c64_t16": (Axis(8, 1), Axis(1, 1)),
    "c8_t128": (Axis(1, 1), Axis(8, 8)),
    "token_first": (Axis(4, 4), Axis(2, 1)),
    "stripe_c": (Axis(4, 1, True), Axis(2, 2)),
    "stripe_t": (Axis(4, 1), Axis(2, 2, True)),
}


def check_ownership(c, t):
    # No two owners may write the same scratch fragment. Both waves
    # share this mapping and are separated by the stock read/write fence.
    if c.count * t.count != 8:
        raise ValueError("Expected eight accumulators per wave")
    actual = [(x, y) for sg in range(8) for y in t.fragments(sg) for x in c.fragments(sg)]
    if sorted(actual) != [(x, y) for x in range(8) for y in range(8)]:
        raise ValueError("Invalid MM128 fragment ownership")


def reshape(q5, name):
    c, t = LAYOUTS[name]
    check_ownership(c, t)
    # Use the production specialization for C64T16. Other shapes only
    # change the stock fragment counts, origin and matching strides.
    if name == "c64_t16":
        return q5
    edits = [
        ("channel_frags = 4;", f"channel_frags = {c.count};", 1),
        ("token_frags = 2;", f"token_frags = {t.count};", 1),
        ("channel_frags * (sgitg % (8 / channel_frags))", c.origin, 1),
        ("token_frags * (sgitg / (8 / channel_frags))", t.origin, 1),
        ("lsma + 64*i", f"lsma + {64*c.stride}*i", 1),
        ("lsmb + 64*i", f"lsmb + {64*t.stride}*i", 1),
        ("lsmb_upper + 64*i", f"lsmb_upper + {64*t.stride}*i", 1),
        ("sg_out + 8*(i%channel_frags) + 8*MM_NR0*(i/channel_frags)",
         f"sg_out + {8*c.stride}*(i%channel_frags) + {8*t.stride}*MM_NR0*(i/channel_frags)", 2),
    ]
    for old, new, count in edits:
        if q5.count(old) != count:
            raise ValueError("Unexpected MM128 geometry near " + old)
        q5 = q5.replace(old, new)
    return q5
