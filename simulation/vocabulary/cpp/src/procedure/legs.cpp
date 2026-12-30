// The legs of a final's procedure (header: `masks/procedure/legs.hpp`).
//
// C++ NOTES FOR THE READER
// - `bits & (bits - 1)` clears the lowest set bit; `__builtin_ctzll(bits)` (GCC/Clang) is the index of the lowest set
//   bit: the loop `for (b = set; b; b &= b - 1) i = ctz(b)` visits every member of a set of legs.
// - `std::hypot(x, y)` is sqrt(x² + y²); a comparison with NaN is false, so a NaN field turns its test off (`s < NaN`).

#include "masks/procedure/legs.hpp"

#include <cmath>

namespace masks {

const char* const LEG_FIELD_NAMES[LEG_FIELD_COUNT] = {
    "start_e",        "start_n",          "along_e",        "along_n",          "length_m",
    "half_width_m",   "wide_half_width_m", "wide_until_m",   "wide_taper_m",     "taper_from_m",
    "taper_length_m", "faf_half_width_m",  "turn_radius_m",  "floor_m",          "into_final",
};

namespace {

// The half width of a leg's primary area at the distance `s` along it (`Leg.half_width_at`): beyond 30 NM from the ARP
// the wide one, narrowing linearly after the 30 NM point; within 2 NM of the PFAF narrowing linearly to the X OCS's
// outer boundary abeam it. A NaN place turns its part off.
double half_width_at(const double* g, double s) {
    double w = g[HALF_WIDTH_M];
    if (s < g[WIDE_UNTIL_M]) w = g[WIDE_HALF_WIDTH_M];
    else if (s < g[WIDE_UNTIL_M] + g[WIDE_TAPER_M])
        w = g[WIDE_HALF_WIDTH_M] + (s - g[WIDE_UNTIL_M]) * (g[HALF_WIDTH_M] - g[WIDE_HALF_WIDTH_M]) / g[WIDE_TAPER_M];
    if (s > g[TAPER_FROM_M])
        w = g[HALF_WIDTH_M] + (s - g[TAPER_FROM_M]) * (g[FAF_HALF_WIDTH_M] - g[HALF_WIDTH_M]) / g[TAPER_LENGTH_M];
    return w;
}

}  // namespace

bool on_leg(const double* g, double e_m, double n_m) {
    // The offset from the first fix in the leg's axes: `s` along it, `off` across it (numpy's `Leg.contains` before).
    const double de = e_m - g[START_E], dn = n_m - g[START_N];
    const double s = de * g[LEG_ALONG_E] + dn * g[LEG_ALONG_N];
    const double off = std::abs(de * g[LEG_ALONG_N] - dn * g[LEG_ALONG_E]);
    if (s >= 0.0 && s <= g[LENGTH_M] && off <= half_width_at(g, s)) return true;
    // The turn disk about the last fix (the outer arc of a fly-by turn, 8260.58D 1-2-5 d(1)).
    const double end_e = g[START_E] + g[LENGTH_M] * g[LEG_ALONG_E], end_n = g[START_N] + g[LENGTH_M] * g[LEG_ALONG_N];
    return std::hypot(e_m - end_e, n_m - end_n) <= g[TURN_RADIUS_M];
}

std::uint64_t legs_holding(const Legs& legs, std::size_t b, std::size_t k, double e_m, double n_m) {
    std::uint64_t out = 0;
    for (std::size_t l = 0; l < legs.count; ++l)
        if (on_leg(legs.at(b, k, l), e_m, n_m)) out |= 1ull << l;
    return out;
}

std::uint64_t legs_following(const Legs& legs, std::size_t b, std::size_t k, std::uint64_t on) {
    std::uint64_t out = 0;
    for (std::uint64_t rest = on; rest; rest &= rest - 1)
        out |= legs.next_of(b, k, static_cast<std::size_t>(__builtin_ctzll(rest)));
    return out;
}

bool into_final(const Legs& legs, std::size_t b, std::size_t k, std::uint64_t on) {
    for (std::uint64_t rest = on; rest; rest &= rest - 1)
        if (legs.at(b, k, static_cast<std::size_t>(__builtin_ctzll(rest)))[INTO_FINAL] == 1.0) return true;
    return false;
}

std::uint64_t legs_after(const Legs& legs, std::size_t b, std::size_t k, std::uint64_t before, std::uint64_t holding) {
    if (before == 0) return holding;
    const std::uint64_t kept = holding & (before | legs_following(legs, b, k, before));
    return kept ? kept : holding;
}

}  // namespace masks
