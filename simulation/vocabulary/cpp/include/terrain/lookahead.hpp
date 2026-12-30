// Rule 16's look-ahead table (`vocabulary.terrain.lookahead_table`; design note
// `notes/terrain_lookahead_table.zh.md`): for each cell of one airport's grid,
// each sector of directions and each length tier, the highest value of the cells that some straight run from a point
// of the cell, in a direction of the sector, no longer than the tier, passes over. Rule 15's run (sampled every
// `sample_m` from the aircraft, `masks/procedure/procedure.hpp` `Terrain::run`) is one of those runs, so the table's
// value is at or above the run's: the table never misses terrain the run reads.
//
// THE STENCIL. A point q of a target cell less a point p of the start cell lies in a square of side 2 × cell centred on
// the two cells' offset; the target cell is read when that square meets the sector's wedge (apex the origin, the
// sector's two bearings, radius the tier). The wedge is replaced by the triangle (apex, the two bearings at radius
// tier / cos(sector / 2)), which holds it; square and triangle are tested by their separating axes, touching counted as
// meeting (`TOUCH_M`). The offsets depend only on the sector and the tier, so they are found once and each cell's
// values read through them.
//
// C++ NOTES FOR THE READER
// - `std::int16_t` is a 16-bit integer: the table holds whole metres, each rounded up (the table stays at or above).
// - `std::thread` runs a function on another thread; `join` waits for it. The build splits the rows of cells.
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace terrain {

// A table value with no cell under it (every cell it reads outside the grid or without data): −inf when read.
constexpr std::int16_t TABLE_NONE = std::numeric_limits<std::int16_t>::min();
// How near a square and a triangle count as meeting, m: covers the rounding of a bearing at a sector's edge.
constexpr double TOUCH_M = 1e-3;

// The table of a grid's `values` [rows, cols] (row-major; row i north of row i − 1, column j east of j − 1; −inf: no
// data), cells of `cell_m`: [rows, cols, sectors, tiers] with sectors = 360 / `sector_deg` (bearings from north,
// clockwise; sector m covers [m × sector_deg, (m + 1) × sector_deg]) and `tiers_m` ascending. Built on `threads`
// threads. Throws std::invalid_argument for a sector that does not divide 360, tiers not ascending and positive, or a
// value beyond the 16-bit range.
std::vector<std::int16_t> lookahead_table(const double* values, std::size_t rows, std::size_t cols, double cell_m,
                                          double sector_deg, const std::vector<double>& tiers_m, int threads);

// One airport's table as the masks read it.
struct TableView {
    const std::int16_t* values = nullptr;   // [rows, cols, sectors, tiers]
    std::size_t cols = 0, sectors = 0, tiers = 0;
    double sector_deg = 0.0;
    const double* tiers_m = nullptr;         // [tiers], ascending

    // The value for a run from cell (i, j) in the direction (dir_e, dir_n) (a unit vector) of length `length_m`:
    // the sector of its bearing, the first tier at or above its length. False (out untouched) when the run is longer
    // than the last tier (or its length is not a number).
    bool at(std::size_t i, std::size_t j, double dir_e, double dir_n, double length_m, double& out) const;
};

}  // namespace terrain
