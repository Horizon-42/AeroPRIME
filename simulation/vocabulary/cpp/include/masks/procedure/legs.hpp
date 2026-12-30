// The legs of a final's procedure before its FAF, and the legs an aircraft may be on (procedure rules 5 and 6,
// `masks/procedure/procedure.hpp`). A leg is one row of numbers in the order of `LegField`
// (`vocabulary.masks.procedure.leg_values` builds it by `LEG_FIELD_NAMES`).
//
// C++ NOTES FOR THE READER
// - A set of legs is a `std::uint64_t` used as 64 bits: bit i set means leg i is in the set (`1ull << i`); `a | b` is
//   the union, `a & b` the intersection, `0` the empty set. A final has at most 64 legs (Python refuses more).
#pragma once

#include <cstddef>
#include <cstdint>

namespace masks {

// One leg of a final's procedure before its FAF (`vocabulary.masks.procedure.Leg`): a straight line between two fixes and
// its primary area (FAA Order 8260.58D 3-1-3, 3-1-4, 1-2-5), heights above E.
enum LegField : int {
    START_E = 0,        // the leg's first fix in the airport frame, m (NaN: no leg at this place)
    START_N,
    LEG_ALONG_E,        // the unit vector from its first fix to its last
    LEG_ALONG_N,
    LENGTH_M,           // its length, m
    HALF_WIDTH_M,       // the primary area's half width, m ...
    WIDE_HALF_WIDTH_M,  // ... beyond 30 NM from the ARP, m ...
    WIDE_UNTIL_M,       // ... up to this distance along the leg (NaN: never beyond 30 NM), m, ...
    WIDE_TAPER_M,       // ... then narrowing linearly over this length to HALF_WIDTH_M, m
    TAPER_FROM_M,       // from this distance along the leg (NaN: never) the half width narrows linearly ...
    TAPER_LENGTH_M,     // ... over this length (2 NM, to the PFAF, may run on past the leg's end) ...
    FAF_HALF_WIDTH_M,   // ... to this half width abeam the PFAF (the X OCS outer boundary), m
    TURN_RADIUS_M,      // a disk about the last fix where a turn follows (the outer arc), m (NaN: none)
    LEG_FLOOR_M,        // the leg's lowest altitude above E (its last fix's), m
    INTO_FINAL,         // 1 when the leg ends at the FAF (the final's region follows), else 0
    LEG_FIELD_COUNT
};
extern const char* const LEG_FIELD_NAMES[LEG_FIELD_COUNT];

// Each aircraft's legs, [B, K, L, LEG_FIELD_COUNT], and the legs that follow each, [B, K, L] (a set): aircraft b's
// candidate k's leg l. A place without a leg is NaN in every field and is followed by none.
struct Legs {
    const double* data = nullptr;
    const std::uint64_t* next = nullptr;
    std::size_t aircraft = 0, width = 0, count = 0;  // B, K, L

    const double* at(std::size_t b, std::size_t k, std::size_t l) const {
        return data + ((b * width + k) * count + l) * LEG_FIELD_COUNT;
    }
    std::uint64_t next_of(std::size_t b, std::size_t k, std::size_t l) const {
        return next[(b * width + k) * count + l];
    }
};

// Whether (e, n) is inside a leg's area: alongside it within its half width there, or inside its turn disk.
bool on_leg(const double* leg, double e_m, double n_m);
// The legs of one final whose areas hold (e, n), as a set.
std::uint64_t legs_holding(const Legs& legs, std::size_t b, std::size_t k, double e_m, double n_m);
// The legs that follow the legs of `on` (a set), and whether one of them ends at the FAF.
std::uint64_t legs_following(const Legs& legs, std::size_t b, std::size_t k, std::uint64_t on);
bool into_final(const Legs& legs, std::size_t b, std::size_t k, std::uint64_t on);

// The legs an aircraft may be on at a row: `before` the set of its row before,
// `holding` the legs whose areas hold it now. Before it is on the procedure (`before` empty), every leg holding it;
// on it, the legs of `before` and those that follow them that hold it; none of those, every leg holding it again.
std::uint64_t legs_after(const Legs& legs, std::size_t b, std::size_t k, std::uint64_t before, std::uint64_t holding);

}  // namespace masks
