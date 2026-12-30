// The airports' terrain grids as the C++ readers take them (`vocabulary.terrain`: one file per airport, two layers;
// `GridStack.arrays()` hands one layer of a batch over). One lookup for every reader: procedure mask rule 15 (its
// `floor_msl` layer above E, `masks/procedure/procedure.hpp` `Terrain`) and the executor's terrain contact (its
// `top_msl` layer, MSL, `autopilot/ends.hpp` `terrain_contact`). Header-only, plain C++.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace terrain {

// One airport's grid of one layer: [rows (north), cols (east)] values, its south-west corner (east, north) in the
// airport frame, the cell. `vocabulary.terrain.TerrainGrid.at`'s twin.
struct GridView {
    const double* values = nullptr;
    double origin_e_m = 0.0, origin_n_m = 0.0, cell_m = 0.0;
    std::size_t rows = 0, cols = 0;

    // The cell under (e, n): its row i and column j; false outside the grid.
    bool cell(double e_m, double n_m, std::size_t& i, std::size_t& j) const {
        const double fi = std::floor((n_m - origin_n_m) / cell_m);
        const double fj = std::floor((e_m - origin_e_m) / cell_m);
        if (!(fi >= 0 && fj >= 0 && fi < static_cast<double>(rows) && fj < static_cast<double>(cols))) return false;
        i = static_cast<std::size_t>(fi);
        j = static_cast<std::size_t>(fj);
        return true;
    }
    // The value of the cell under (e, n); −inf outside the grid.
    double at(double e_m, double n_m) const {
        std::size_t i = 0, j = 0;
        if (!cell(e_m, n_m, i, j)) return -std::numeric_limits<double>::infinity();
        return values[i * cols + j];
    }
};

// A batch's grids of one layer (`vocabulary.terrain.GridStack`): [airports, rows, cols] values, the corners
// [airports, 2], each aircraft's grid [B].
struct Stack {
    const double* values = nullptr;
    const double* origins = nullptr;
    const std::int64_t* airport = nullptr;
    std::size_t airports = 0, rows = 0, cols = 0;
    double cell_m = 0.0;

    bool given() const { return values != nullptr; }
    // Aircraft b's grid.
    GridView of(std::size_t b) const {
        const std::size_t a = static_cast<std::size_t>(airport[b]);
        return GridView{values + a * rows * cols, origins[2 * a], origins[2 * a + 1], cell_m, rows, cols};
    }
};

}  // namespace terrain
