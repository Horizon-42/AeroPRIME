// Rule 16's look-ahead table (header: `terrain/lookahead.hpp`).

#include "terrain/lookahead.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <stdexcept>
#include <string>
#include <thread>

namespace terrain {

namespace {

constexpr double DEG = 3.14159265358979323846 / 180.0;

struct Point {
    double x, y;  // east, north, m
};

// Whether the closed square of centre (cx, cy) and half side h meets the closed triangle `t`, within `TOUCH_M`: no
// separating axis among the square's two and the triangle's three edge normals.
bool meets(double cx, double cy, double h, const std::array<Point, 3>& t) {
    const std::array<Point, 4> square{{{cx - h, cy - h}, {cx + h, cy - h}, {cx + h, cy + h}, {cx - h, cy + h}}};
    const auto apart = [&](double ax, double ay) {
        double s_lo = INFINITY, s_hi = -INFINITY, t_lo = INFINITY, t_hi = -INFINITY;
        for (const Point& p : square) {
            const double v = p.x * ax + p.y * ay;
            s_lo = std::min(s_lo, v);
            s_hi = std::max(s_hi, v);
        }
        for (const Point& p : t) {
            const double v = p.x * ax + p.y * ay;
            t_lo = std::min(t_lo, v);
            t_hi = std::max(t_hi, v);
        }
        return s_hi < t_lo - TOUCH_M || t_hi < s_lo - TOUCH_M;
    };
    if (apart(1.0, 0.0) || apart(0.0, 1.0)) return false;
    for (std::size_t k = 0; k < 3; ++k) {
        const Point& a = t[k];
        const Point& b = t[(k + 1) % 3];
        const double ex = b.x - a.x, ey = b.y - a.y, length = std::hypot(ex, ey);
        if (apart(-ey / length, ex / length)) return false;
    }
    return true;
}

// One offset of a sector's stencil: rows and columns from the start cell, and the first tier that reads it.
struct Offset {
    long di, dj;
    std::size_t tier;
};

// The offsets of sector m: every target cell whose square (side 2 × cell around the offset) meets the triangle of
// some tier, with the first such tier (the triangles grow with the tier, so it reads every later tier too).
std::vector<Offset> stencil(std::size_t m, double cell_m, double sector_deg, const std::vector<double>& tiers_m) {
    const double a = static_cast<double>(m) * sector_deg * DEG, b = static_cast<double>(m + 1) * sector_deg * DEG;
    const double widen = 1.0 / std::cos(0.5 * sector_deg * DEG);
    std::vector<std::array<Point, 3>> triangles;
    for (const double tier : tiers_m) {
        const double r = tier * widen;
        triangles.push_back({{{0.0, 0.0}, {r * std::sin(a), r * std::cos(a)}, {r * std::sin(b), r * std::cos(b)}}});
    }
    const long reach = static_cast<long>(std::ceil(tiers_m.back() * widen / cell_m)) + 1;
    std::vector<Offset> out;
    for (long di = -reach; di <= reach; ++di)
        for (long dj = -reach; dj <= reach; ++dj)
            for (std::size_t t = 0; t < triangles.size(); ++t)
                if (meets(static_cast<double>(dj) * cell_m, static_cast<double>(di) * cell_m, cell_m, triangles[t])) {
                    out.push_back(Offset{di, dj, t});
                    break;
                }
    return out;
}

// Whole metres at or above `value`; `TABLE_NONE` for −inf.
std::int16_t rounded_up(double value) {
    if (value == -INFINITY) return TABLE_NONE;
    const double up = std::ceil(value);
    if (!(up > static_cast<double>(TABLE_NONE) && up <= static_cast<double>(std::numeric_limits<std::int16_t>::max())))
        throw std::invalid_argument("a terrain value beyond the look-ahead table's 16-bit range: " + std::to_string(value));
    return static_cast<std::int16_t>(up);
}

}  // namespace

std::vector<std::int16_t> lookahead_table(const double* values, std::size_t rows, std::size_t cols, double cell_m,
                                          double sector_deg, const std::vector<double>& tiers_m, int threads) {
    const double sectors_real = 360.0 / sector_deg;
    const std::size_t sectors = static_cast<std::size_t>(std::llround(sectors_real));
    if (!(sector_deg > 0.0) || std::abs(sectors_real - static_cast<double>(sectors)) > 1e-9)
        throw std::invalid_argument("a look-ahead sector divides 360 degrees, got " + std::to_string(sector_deg));
    if (tiers_m.empty() || !(tiers_m.front() > 0.0) || !std::is_sorted(tiers_m.begin(), tiers_m.end()) ||
        std::adjacent_find(tiers_m.begin(), tiers_m.end()) != tiers_m.end())
        throw std::invalid_argument("the look-ahead tiers are positive and ascending");
    if (threads < 1) throw std::invalid_argument("threads must be 1 or more");
    const std::size_t tiers = tiers_m.size();
    std::vector<std::vector<Offset>> stencils(sectors);
    for (std::size_t m = 0; m < sectors; ++m) stencils[m] = stencil(m, cell_m, sector_deg, tiers_m);

    std::vector<std::int16_t> out(rows * cols * sectors * tiers);
    // Rows [first, last) of start cells: each sector's highest value first reached at each tier, then carried on.
    const auto build = [&](std::size_t first, std::size_t last) {
        std::vector<double> highest(tiers);
        for (std::size_t i = first; i < last; ++i)
            for (std::size_t j = 0; j < cols; ++j)
                for (std::size_t m = 0; m < sectors; ++m) {
                    std::fill(highest.begin(), highest.end(), -INFINITY);
                    for (const Offset& o : stencils[m]) {
                        const long ti = static_cast<long>(i) + o.di, tj = static_cast<long>(j) + o.dj;
                        if (ti < 0 || tj < 0 || ti >= static_cast<long>(rows) || tj >= static_cast<long>(cols)) continue;
                        highest[o.tier] = std::max(highest[o.tier], values[static_cast<std::size_t>(ti) * cols +
                                                                           static_cast<std::size_t>(tj)]);
                    }
                    std::int16_t* cell = out.data() + ((i * cols + j) * sectors + m) * tiers;
                    double carried = -INFINITY;
                    for (std::size_t t = 0; t < tiers; ++t) {
                        carried = std::max(carried, highest[t]);
                        cell[t] = rounded_up(carried);
                    }
                }
    };
    const std::size_t workers = std::min<std::size_t>(static_cast<std::size_t>(threads), std::max<std::size_t>(rows, 1));
    std::vector<std::thread> pool;
    std::vector<std::exception_ptr> errors(workers);
    for (std::size_t w = 0; w < workers; ++w)
        pool.emplace_back([&, w]() {
            try {
                build(rows * w / workers, rows * (w + 1) / workers);
            } catch (...) {
                errors[w] = std::current_exception();
            }
        });
    for (std::thread& t : pool) t.join();
    for (const std::exception_ptr& e : errors)
        if (e) std::rethrow_exception(e);
    return out;
}

bool TableView::at(std::size_t i, std::size_t j, double dir_e, double dir_n, double length_m, double& out) const {
    if (!(length_m >= 0.0 && length_m <= tiers_m[tiers - 1])) return false;
    std::size_t t = 0;
    while (tiers_m[t] < length_m) ++t;
    double bearing = std::atan2(dir_e, dir_n) / DEG;
    if (bearing < 0.0) bearing += 360.0;
    std::size_t m = static_cast<std::size_t>(std::floor(bearing / sector_deg));
    if (m >= sectors) m = 0;  // 360° itself: north, the edge sector 0 also holds
    const std::int16_t value = values[((i * cols + j) * sectors + m) * tiers + t];
    out = value == TABLE_NONE ? -INFINITY : static_cast<double>(value);
    return true;
}

}  // namespace terrain
