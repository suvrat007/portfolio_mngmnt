// xoshiro256++ -- small, fast, sound. mt19937_64 would do too, but carries
// 2.5 KB of state per stream, which we would rather not multiply by threads.

#ifndef QC_INTERNAL_RNG_HPP
#define QC_INTERNAL_RNG_HPP

#include <cmath>
#include <cstdint>

namespace qc {

inline std::uint64_t rotl64(std::uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

// SplitMix64 expands one seed word into a decorrelated state vector; seeding
// xoshiro straight from a counter leaves structure in the first few outputs.
struct SplitMix64 {
    std::uint64_t state;
    explicit SplitMix64(std::uint64_t s) : state(s) {}
    std::uint64_t next() {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
};

struct Xoshiro256pp {
    std::uint64_t s[4];

    explicit Xoshiro256pp(std::uint64_t seed) {
        SplitMix64 sm(seed);
        for (int i = 0; i < 4; ++i) s[i] = sm.next();
    }

    std::uint64_t next() {
        const std::uint64_t result = rotl64(s[0] + s[3], 23) + s[0];
        const std::uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl64(s[3], 45);
        return result;
    }

    // 53 significant bits in [0, 1). Divisor written out rather than as a
    // hex-float literal, which only became standard C++ in C++17.
    double uniform() {
        return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
    }

    // Exp(1) by inversion. 1 - u lands in (0, 1], so the log is always finite.
    double exponential() { return -std::log(1.0 - uniform()); }
};

}  // namespace qc

#endif  // QC_INTERNAL_RNG_HPP
