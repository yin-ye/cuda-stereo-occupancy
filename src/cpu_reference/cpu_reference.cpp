#include "cpu_reference/cpu_reference.hpp"

#include <algorithm>
#include <bitset>
#include <climits>
#include <cmath>
#include <stdexcept>


namespace cso::ref {

std::vector<uint64_t> census(const uint8_t* image, int w, int h) {
    std::vector<uint64_t> out(static_cast<size_t>(w) * h);
    auto fetch = [&](int x, int y) { return image[y * w + x]; };
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            out[static_cast<size_t>(y) * w + x] = censusAt(x, y, w, h, fetch);
        }
    }
    return out;
}

std::vector<uint8_t> matchingCost(const std::vector<uint64_t>& cl, const std::vector<uint64_t>& cr, int w, int h,
                                  int max_disparity) {
    std::vector<uint8_t> cost(static_cast<size_t>(w) * h * max_disparity);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t p = static_cast<size_t>(y) * w + x;
            for (int d = 0; d < max_disparity; ++d) {
                uint8_t c = kInvalidCost;
                if (x - d >= 0) {
                    c = static_cast<uint8_t>(std::bitset<64>(cl[p] ^ cr[p - d]).count());
                }
                cost[p * max_disparity + d] = c;
            }
        }
    }
    return cost;
}

namespace {

// Walks every path of one direction and adds L_r into `sum`.
void aggregateDirection(const std::vector<uint8_t>& cost, int w, int h, int D, int dx, int dy, int p1, int p2,
                        std::vector<uint16_t>& sum) {
    std::vector<int> prev(D);
    std::vector<int> cur(D);
    // Path starts, in the same order and with the same rules as the GPU kernel.
    std::vector<std::pair<int, int>> starts;
    if (dy == 0) {
        for (int y = 0; y < h; ++y) starts.emplace_back(dx > 0 ? 0 : w - 1, y);
    } else if (dx == 0) {
        for (int x = 0; x < w; ++x) starts.emplace_back(x, dy > 0 ? 0 : h - 1);
    } else {
        for (int i = 0; i < w; ++i) starts.emplace_back(dx > 0 ? i : w - 1 - i, dy > 0 ? 0 : h - 1);
        for (int k = 1; k < h; ++k) starts.emplace_back(dx > 0 ? 0 : w - 1, dy > 0 ? k : h - 1 - k);
    }
    const int big = INT_MAX / 2;
    for (auto [x, y] : starts) {
        bool first = true;
        int prev_min = 0;
        while (x >= 0 && x < w && y >= 0 && y < h) {
            const size_t base = (static_cast<size_t>(y) * w + x) * D;
            for (int d = 0; d < D; ++d) {
                const int c = cost[base + d];
                if (first) {
                    cur[d] = c;
                } else {
                    const int dm1 = d > 0 ? prev[d - 1] : big;
                    const int dp1 = d < D - 1 ? prev[d + 1] : big;
                    const int best = std::min(std::min(prev[d], prev_min + p2), std::min(dm1, dp1) + p1);
                    cur[d] = c + best - prev_min;
                }
            }
            first = false;
            prev_min = *std::min_element(cur.begin(), cur.end());
            for (int d = 0; d < D; ++d) sum[base + d] = static_cast<uint16_t>(sum[base + d] + cur[d]);
            std::swap(prev, cur);
            x += dx;
            y += dy;
        }
    }
}

}  // namespace

std::vector<uint16_t> aggregate(const std::vector<uint8_t>& cost, int w, int h, const SgmParams& p) {
    const int D = p.max_disparity;
    std::vector<uint16_t> sum(cost.size(), 0);
    const int dirs4[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    const int diag[4][2] = {{1, 1}, {-1, -1}, {1, -1}, {-1, 1}};
    for (const auto& r : dirs4) aggregateDirection(cost, w, h, D, r[0], r[1], p.p1, p.p2, sum);
    if (p.paths == 8) {
        for (const auto& r : diag) aggregateDirection(cost, w, h, D, r[0], r[1], p.p1, p.p2, sum);
    } else if (p.paths != 4) {
        throw std::invalid_argument("paths must be 4 or 8");
    }
    return sum;
}

std::vector<float> winnerTakesAll(const std::vector<uint16_t>& sum, int w, int h, const SgmParams& p) {
    const int D = p.max_disparity;
    std::vector<float> disp(static_cast<size_t>(w) * h, kInvalidDisparity);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t pix = static_cast<size_t>(y) * w + x;
            const uint16_t* s = &sum[pix * D];
            const int last = std::min(x, D - 1);  // candidates d <= x
            int best_d = 0;
            for (int d = 1; d <= last; ++d) {
                if (s[d] < s[best_d]) best_d = d;  // strict: ties keep the smaller d
            }
            const unsigned best_cost = s[best_d];
            unsigned second = UINT_MAX;
            for (int d = 0; d <= last; ++d) {
                if (std::abs(d - best_d) > 1) second = std::min<unsigned>(second, s[d]);
            }
            bool valid = true;
            if (p.uniqueness > 0 && second != UINT_MAX) {
                valid = static_cast<unsigned long long>(best_cost) * (100 + p.uniqueness) <=
                        static_cast<unsigned long long>(second) * 100;
            }
            if (!valid) continue;
            float out = static_cast<float>(best_d);
            if (best_d > 0 && best_d < D - 1 && best_d + 1 <= x) {
                out += subpixelOffset(s[best_d - 1], static_cast<int>(best_cost), s[best_d + 1]);
            }
            disp[pix] = out;
        }
    }
    return disp;
}

std::vector<int16_t> rightDisparity(const std::vector<uint16_t>& sum, int w, int h, int D) {
    std::vector<int16_t> out(static_cast<size_t>(w) * h, -1);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t pix = static_cast<size_t>(y) * w + x;
            int best_d = -1;
            unsigned best = UINT_MAX;
            for (int d = 0; d < D && x + d < w; ++d) {
                const unsigned v = sum[(pix + d) * D + d];
                if (v < best) {
                    best = v;
                    best_d = d;
                }
            }
            out[pix] = static_cast<int16_t>(best_d);
        }
    }
    return out;
}

void leftRightCheck(std::vector<float>& disp, const std::vector<int16_t>& dr, int w, int h, int max_diff) {
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float& d = disp[static_cast<size_t>(y) * w + x];
            if (d < 0.0f) continue;
            const int xr = x - static_cast<int>(std::nearbyint(d));  // round half to even, like __float2int_rn
            const int r = xr >= 0 ? dr[static_cast<size_t>(y) * w + xr] : -1;
            if (r < 0 || std::fabs(d - static_cast<float>(r)) > static_cast<float>(max_diff)) d = kInvalidDisparity;
        }
    }
}

std::vector<float> median3x3(const std::vector<float>& in, int w, int h) {
    std::vector<float> out(in.size(), kInvalidDisparity);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            if (in[static_cast<size_t>(y) * w + x] < 0.0f) continue;
            std::vector<float> v;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const int xx = x + dx;
                    const int yy = y + dy;
                    if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
                    const float d = in[static_cast<size_t>(yy) * w + xx];
                    if (d >= 0.0f) v.push_back(d);
                }
            }
            std::sort(v.begin(), v.end());
            out[static_cast<size_t>(y) * w + x] = v[v.size() / 2];
        }
    }
    return out;
}

std::vector<float> computeDisparity(const uint8_t* left, const uint8_t* right, int w, int h, const SgmParams& p) {
    const auto cl = census(left, w, h);
    const auto cr = census(right, w, h);
    const auto cost = matchingCost(cl, cr, w, h, p.max_disparity);
    const auto sum = aggregate(cost, w, h, p);
    auto disp = winnerTakesAll(sum, w, h, p);
    if (p.lr_check) leftRightCheck(disp, rightDisparity(sum, w, h, p.max_disparity), w, h, p.lr_max_diff);
    return p.median ? median3x3(disp, w, h) : disp;
}

OccupancyResult occupancy(const std::vector<float>& disp, int w, int h, const StereoCamera& cam,
                          const OccupancyParams& g) {
    const int gw = g.width();
    const int gd = g.depth();
    OccupancyResult r;
    r.ground_votes.assign(static_cast<size_t>(gw) * gd, 0);
    r.obstacle_votes.assign(static_cast<size_t>(gw) * gd, 0);
    r.cells.assign(static_cast<size_t>(gw) * gd, 0);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const float d = disp[static_cast<size_t>(y) * w + x];
            if (d < g.min_disparity) continue;
            const float Z = cam.fx * cam.baseline / d;
            const float X = (static_cast<float>(x) - cam.cx) * Z / cam.fx;
            const float Y = (static_cast<float>(y) - cam.cy) * Z / cam.fx;
            int cell = 0;
            if (!cellIndex(X, Z, g, gw, gd, cell)) continue;
            const float height = cam.height_above_ground - Y;
            if (std::fabs(height) <= g.ground_tolerance) {
                ++r.ground_votes[cell];
            } else if (height >= g.obstacle_min && height <= g.obstacle_max) {
                ++r.obstacle_votes[cell];
            }
        }
    }
    for (size_t i = 0; i < r.cells.size(); ++i) {
        CellState s = CellState::kUnknown;
        if (r.obstacle_votes[i] >= static_cast<uint32_t>(g.occupied_min_hits)) {
            s = CellState::kOccupied;
        } else if (r.ground_votes[i] > 0) {
            s = CellState::kFree;
        }
        r.cells[i] = static_cast<uint8_t>(s);
    }
    return r;
}

}  // namespace cso::ref
