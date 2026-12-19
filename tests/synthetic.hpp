// Synthetic stereo pairs with known disparity, for tests.
#pragma once

#include <cstdint>
#include <random>
#include <vector>

namespace cso::test {

struct Pair {
    int w = 0;
    int h = 0;
    std::vector<uint8_t> left;
    std::vector<uint8_t> right;
};

// Random texture, blurred slightly so census has structure to match.
inline std::vector<uint8_t> texture(int w, int h, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(0, 255);
    std::vector<int> raw(static_cast<size_t>(w) * h);
    for (auto& v : raw) v = dist(rng);
    std::vector<uint8_t> out(raw.size());
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            int s = 0, n = 0;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const int xx = x + dx, yy = y + dy;
                    if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
                    s += raw[static_cast<size_t>(yy) * w + xx];
                    ++n;
                }
            }
            out[static_cast<size_t>(y) * w + x] = static_cast<uint8_t>(s / n);
        }
    }
    return out;
}

// A fronto-parallel plane: every left pixel (x, y) shows right pixel (x - d, y).
// Built from one texture of width w + d: left(x) = T(x), right(x) = T(x + d),
// so right(x - d) = T(x) = left(x).
inline Pair shiftedPlane(int w, int h, int disparity, unsigned seed) {
    Pair p;
    p.w = w;
    p.h = h;
    const int tw = w + disparity;
    const auto t = texture(tw, h, seed);
    p.left.resize(static_cast<size_t>(w) * h);
    p.right.resize(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            p.left[static_cast<size_t>(y) * w + x] = t[static_cast<size_t>(y) * tw + x];
            p.right[static_cast<size_t>(y) * w + x] = t[static_cast<size_t>(y) * tw + x + disparity];
        }
    }
    return p;
}

// Two random, unrelated images: exercises every code path with arbitrary costs.
inline Pair randomPair(int w, int h, unsigned seed) {
    Pair p;
    p.w = w;
    p.h = h;
    p.left = texture(w, h, seed);
    p.right = texture(w, h, seed + 1000);
    return p;
}

}  // namespace cso::test
