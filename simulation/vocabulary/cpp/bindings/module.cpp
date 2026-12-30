// The Python module `vocabulary._masks_cpp`: the masks' computations, called by their Python faces
// (`simulation/vocabulary/grammar.py`, `simulation/vocabulary/masks/procedure.py`, `prior/speaker.py`,
// `simulation/vocabulary/masks/separation.py`). Nothing here keeps state between calls but a `RowJudge`, which keeps the
// paths of one row of the separation mask (its Python face makes one per row and drops it with the row).
//
// Every array comes in as numpy (float64, int64 or bool, C order; another dtype is cast). The binding checks every
// shape here, once, and throws ValueError on a wrong one; the core does not check again. Two groups of arrays travel
// together, as tuples, because the Python side holds them together:
//   in_force  (first [B] bool, runway [B] int64, go_around [B] bool, heading [B] int64, altitude [B] int64,
//              speed [B] int64, heading_runway [B] int64)
//             the words in force of each aircraft (`grammar.in_force_arrays`);
//   procedure (finals [B, K, F] float64, joined [B, K] bool, dipped [B, K] bool, cleared [B] bool,
//              entry_low [B, K] float64, legs [B, K, L, G] float64, next [B, K, L] uint64, on_legs [B, K] uint64,
//              reapproach [B] bool)
//             each aircraft's finals, their legs and its state (`ProcedureMasks.arrays`).
// The procedure rules come in as one dict (`ProcedureRules.values` in Python): `rules`, the numbers of the rules on
// (`Rule`), and the numbers they read, `heading_horizon_s`, `due_s`, `max_intercept_deg`, `gate_beyond_faf_m`, `gate_min_m`
// and `outside_gate_m` (`ProcedureRules` in `procedure.hpp`).
// A mask of a column comes in as a list of four entries, one per column, each None or a [B, words] bool array.
// The heights each aircraft can reach by the step target come in as `reach` (lower [B], upper [B] metres above E,
// `vocabulary.reach.reach_m`, NaN: no bound on that side; path_angle_deg [B]; the reach's model: seconds, normal
// acceleration, lowest and steepest angle, `ReachModel`). The values an altitude word may say come in as `heights`
// (lower, upper, angle lowest, angle steepest) [B] (`Reach`: a level class's levels, then an angle class's angles).
//
// PYBIND11 IN BRIEF
// `PYBIND11_MODULE(name, m)` defines the function CPython calls when the module is imported; `m.def("f", ...)` adds a
// function, `py::class_<T>` a class, `py::arg("x")` names a parameter. A lambda adapts a C++ signature to a Python
// one. pybind11 turns C++ exceptions into Python ones: std::invalid_argument into ValueError, std::out_of_range into
// IndexError. `py::array_t<T, c_style | forcecast>` accepts any array-like and gives a C-ordered buffer of T.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "masks/grammar/grammar.hpp"
#include "masks/procedure/procedure.hpp"
#include "masks/separation/separation.hpp"
#include "masks/compose/compose.hpp"
#include "masks/primitives/motion.hpp"
#include "masks/base/vocabulary.hpp"
#include "reach/reach.hpp"
#include "terrain/lookahead.hpp"

namespace py = pybind11;
using namespace masks;

namespace {

template <typename T>
using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;

using InForceArrays = std::tuple<Array<bool>, Array<std::int64_t>, Array<bool>, Array<std::int64_t>, Array<std::int64_t>,
                                 Array<std::int64_t>, Array<std::int64_t>>;
using ReachArrays = std::tuple<Array<double>, Array<double>, Array<double>, double, double, double, double>;
using HeightsArrays = std::tuple<Array<double>, Array<double>, Array<double>, Array<double>>;
using ProcedureArrays = std::tuple<Array<double>, Array<bool>, Array<bool>, Array<bool>, Array<double>, Array<double>,
                                   Array<std::uint64_t>, Array<std::uint64_t>, Array<bool>>;
using MaskList = std::vector<std::optional<Array<bool>>>;

// ---- shape checks at the boundary

std::string shape_text(const py::array& a) {
    std::string text = "[";
    for (py::ssize_t i = 0; i < a.ndim(); ++i) text += (i ? ", " : "") + std::to_string(a.shape(i));
    return text + "]";
}

template <typename T>
void require_shape(const Array<T>& a, std::vector<py::ssize_t> shape, const std::string& name) {
    bool ok = a.ndim() == static_cast<py::ssize_t>(shape.size());
    for (std::size_t i = 0; ok && i < shape.size(); ++i) ok = a.shape(i) == shape[i];
    if (!ok) {
        std::string wanted = "[";
        for (std::size_t i = 0; i < shape.size(); ++i) wanted += (i ? ", " : "") + std::to_string(shape[i]);
        throw std::invalid_argument(name + " must have the shape " + wanted + "], got " + shape_text(a));
    }
}

template <typename T>
Matrix<const T> matrix(const Array<T>& a) {
    return Matrix<const T>{a.data(), static_cast<std::size_t>(a.shape(0)), static_cast<std::size_t>(a.shape(1))};
}

// The answer as a new numpy bool array (a copy of the core's bytes).
py::array_t<bool> to_numpy(const BoolMatrix& m) {
    py::array_t<bool> out({static_cast<py::ssize_t>(m.rows), static_cast<py::ssize_t>(m.cols)});
    if (!m.values.empty()) std::memcpy(out.mutable_data(), m.values.data(), m.values.size());
    return out;
}

// The words in force of B aircraft, checked: each array [B].
InForceBatch in_force_batch(const InForceArrays& a) {
    const py::ssize_t b = std::get<0>(a).ndim() == 1 ? std::get<0>(a).shape(0) : -1;
    require_shape(std::get<0>(a), {b}, "in_force first");
    require_shape(std::get<1>(a), {b}, "in_force runway");
    require_shape(std::get<2>(a), {b}, "in_force go_around");
    require_shape(std::get<3>(a), {b}, "in_force heading");
    require_shape(std::get<4>(a), {b}, "in_force altitude");
    require_shape(std::get<5>(a), {b}, "in_force speed");
    require_shape(std::get<6>(a), {b}, "in_force heading_runway");
    return InForceBatch{std::get<0>(a).data(), std::get<1>(a).data(), std::get<2>(a).data(), std::get<3>(a).data(),
                        std::get<4>(a).data(), std::get<5>(a).data(), std::get<6>(a).data(),
                        static_cast<std::size_t>(b)};
}

struct ProcedureBatch {
    Finals finals;
    Legs legs;
    ProcedureState state;
};

// Each aircraft's finals, legs and state, checked against B aircraft.
ProcedureBatch procedure_batch(const ProcedureArrays& a, py::ssize_t batch) {
    const Array<double>& finals = std::get<0>(a);
    if (finals.ndim() != 3 || finals.shape(0) != batch || finals.shape(2) != FINAL_FIELD_COUNT)
        throw std::invalid_argument("procedure finals must have the shape [" + std::to_string(batch) + ", K, " +
                                    std::to_string(FINAL_FIELD_COUNT) + "], got " + shape_text(finals));
    const py::ssize_t width = finals.shape(1);
    require_shape(std::get<1>(a), {batch, width}, "procedure joined");
    require_shape(std::get<2>(a), {batch, width}, "procedure dipped");
    require_shape(std::get<3>(a), {batch}, "procedure cleared");
    require_shape(std::get<4>(a), {batch, width}, "procedure entry_low");
    const Array<double>& legs = std::get<5>(a);
    if (legs.ndim() != 4 || legs.shape(0) != batch || legs.shape(1) != width || legs.shape(3) != LEG_FIELD_COUNT ||
        legs.shape(2) > 64)
        throw std::invalid_argument("procedure legs must have the shape [" + std::to_string(batch) + ", " +
                                    std::to_string(width) + ", L ≤ 64, " + std::to_string(LEG_FIELD_COUNT) +
                                    "], got " + shape_text(legs));
    const py::ssize_t count = legs.shape(2);
    require_shape(std::get<6>(a), {batch, width, count}, "procedure next");
    require_shape(std::get<7>(a), {batch, width}, "procedure on_legs");
    require_shape(std::get<8>(a), {batch}, "procedure reapproach");
    return {Finals{finals.data(), static_cast<std::size_t>(batch), static_cast<std::size_t>(width)},
            Legs{legs.data(), std::get<6>(a).data(), static_cast<std::size_t>(batch), static_cast<std::size_t>(width),
                 static_cast<std::size_t>(count)},
            ProcedureState{matrix(std::get<1>(a)), matrix(std::get<2>(a)), std::get<3>(a).data(), matrix(std::get<4>(a)),
                           matrix(std::get<7>(a)), std::get<8>(a).data()}};
}

// The procedure rules from their dict (the header's note); a key missing or another key, or a number that is no
// rule, is refused.
ProcedureRules procedure_rules(const py::dict& d) {
    static const std::vector<std::string> keys = {"rules", "heading_horizon_s", "due_s", "max_intercept_deg",
                                                  "gate_beyond_faf_m", "gate_min_m", "outside_gate_m"};
    if (static_cast<std::size_t>(py::len(d)) != keys.size())
        throw std::invalid_argument("procedure rules: the keys rules, heading_horizon_s, due_s, max_intercept_deg, "
                                    "gate_beyond_faf_m, gate_min_m, outside_gate_m");
    for (const std::string& key : keys)
        if (!d.contains(key)) throw std::invalid_argument("procedure rules: no key " + key);
    ProcedureRules rules;
    for (const int number : d["rules"].cast<std::vector<int>>()) {
        if (number < 1 || number > MOST_RULE || number == 7 || number == 12)
            throw std::invalid_argument("procedure rules: no rule " + std::to_string(number));
        rules.on |= 1u << number;
    }
    rules.heading_horizon_s = d["heading_horizon_s"].cast<double>();
    rules.due_s = d["due_s"].cast<double>();
    rules.max_intercept_deg = d["max_intercept_deg"].cast<double>();
    rules.gate_beyond_faf_m = d["gate_beyond_faf_m"].cast<double>();
    rules.gate_min_m = d["gate_min_m"].cast<double>();
    rules.outside_gate_m = d["outside_gate_m"].cast<double>();
    return rules;
}

// A list of four column masks, each None or [B, its column's words].
ColumnMasks column_masks(const MaskList& masks, const Vocabulary& v, py::ssize_t batch, std::int64_t most) {
    if (masks.size() != COLUMN_COUNT)
        throw std::invalid_argument("a mask list has one entry per column (4), got " + std::to_string(masks.size()));
    ColumnMasks out;
    for (int c = 0; c < COLUMN_COUNT; ++c) {
        if (!masks[c]) continue;
        require_shape(*masks[c], {batch, column_width(v, c, most)}, "the mask of column " + std::to_string(c));
        out[c] = matrix(*masks[c]);
    }
    return out;
}

template <typename T>
const T* vector_of(const Array<T>& a, py::ssize_t batch, const char* name) {
    require_shape(a, {batch}, name);
    return a.data();
}

// A copy of an array of the given shape (the separation mask's row keeps its inputs for the row: numpy may free them).
template <typename T>
std::vector<T> copy_of(const Array<T>& a, std::vector<py::ssize_t> shape, const std::string& name) {
    require_shape(a, std::move(shape), name);
    return std::vector<T>(a.data(), a.data() + a.size());
}

std::vector<std::uint8_t> bytes_of(const Array<bool>& a, std::vector<py::ssize_t> shape, const std::string& name) {
    require_shape(a, std::move(shape), name);
    std::vector<std::uint8_t> out(static_cast<std::size_t>(a.size()));
    for (py::ssize_t i = 0; i < a.size(); ++i) out[static_cast<std::size_t>(i)] = a.data()[i] ? 1 : 0;
    return out;
}

py::array_t<bool> to_numpy(const std::vector<std::uint8_t>& v) {
    py::array_t<bool> out(static_cast<py::ssize_t>(v.size()));
    if (!v.empty()) std::memcpy(out.mutable_data(), v.data(), v.size());
    return out;
}

// A [rows, cols] numpy array of a row-major vector (a copy).
template <typename T, typename U = T>
py::array_t<U> to_numpy(const std::vector<T>& v, py::ssize_t rows, py::ssize_t cols) {
    py::array_t<U> out({rows, cols});
    std::copy(v.begin(), v.end(), out.mutable_data());
    return out;
}

std::int64_t most_of(const Array<std::int64_t>& candidates) {
    const std::int64_t* c = candidates.data();
    return candidates.size() ? *std::max_element(c, c + candidates.size()) : 0;
}

// An air-referenced vocabulary's airspeed and wind of each aircraft (`AirMotion`): None, or the arrays (airspeed,
// wind east, wind north), each [B]. The arrays are held here, so the pointers live as long as this value.
using AirArrays = std::optional<std::tuple<Array<double>, Array<double>, Array<double>>>;
struct HeldAir {
    AirArrays arrays;
    AirMotion motion;
};
HeldAir held_air(const AirArrays& air, py::ssize_t batch) {
    HeldAir out{air, AirMotion{}};
    if (out.arrays) {
        out.motion.airspeed_mps = vector_of(std::get<0>(*out.arrays), batch, "airspeed_mps");
        out.motion.wind_e_mps = vector_of(std::get<1>(*out.arrays), batch, "wind_e_mps");
        out.motion.wind_n_mps = vector_of(std::get<2>(*out.arrays), batch, "wind_n_mps");
    }
    return out;
}

// One layer of the batch's terrain grids (`terrain::Stack`; `vocabulary.terrain.GridStack.arrays()`): (values
// [airports, rows, cols], origins [airports, 2], each aircraft's grid [B], cell), checked against a batch of `batch`.
using StackTuple = std::tuple<Array<double>, Array<double>, Array<std::int64_t>, double>;
terrain::Stack stack_of(const StackTuple& t, py::ssize_t batch) {
    const Array<double>& values = std::get<0>(t);
    if (values.ndim() != 3) throw std::invalid_argument("terrain grids are [airports, rows, cols], got " +
                                                         shape_text(values));
    require_shape(std::get<1>(t), {values.shape(0), 2}, "terrain origins");
    terrain::Stack out;
    out.values = values.data();
    out.origins = std::get<1>(t).data();
    out.airport = vector_of(std::get<2>(t), batch, "terrain airport");
    for (py::ssize_t b = 0; b < batch; ++b)
        if (out.airport[b] < 0 || out.airport[b] >= values.shape(0))
            throw std::out_of_range("an aircraft's terrain grid beyond the batch's grids");
    out.airports = static_cast<std::size_t>(values.shape(0));
    out.rows = static_cast<std::size_t>(values.shape(1));
    out.cols = static_cast<std::size_t>(values.shape(2));
    out.cell_m = std::get<3>(t);
    if (!(out.cell_m > 0)) throw std::invalid_argument("a terrain grid's cell is positive");
    return out;
}

// Rule 15's terrain (`Terrain`; `ProcedureMasks.terrain_inputs`): None, or the tuple (floors as a `StackTuple`'s four,
// sample, T), with each aircraft's track [B] (compass degrees true). Held here, so the pointers live as long as this
// value.
using TerrainTuple = std::optional<std::tuple<Array<double>, Array<double>, Array<std::int64_t>, double, double, double>>;
// Rule 16's tables (`ProcedureMasks.terrain_inputs`): None, or (each airport's table [rows, cols, sectors, tiers] in
// the order of the grids, the sector, the tiers).
using TablesTuple = std::optional<std::tuple<std::vector<Array<std::int16_t>>, double, Array<double>>>;
struct HeldTerrain {
    TerrainTuple arrays;
    std::optional<Array<double>> track;
    TablesTuple tables;
    std::shared_ptr<std::vector<terrain::TableView>> views;  // shared: a copy of this value points at the same views
    Terrain terrain;
};
HeldTerrain held_terrain(const TerrainTuple& terrain, const std::optional<Array<double>>& track_deg,
                         py::ssize_t batch, const TablesTuple& tables = std::nullopt) {
    HeldTerrain out{terrain, track_deg, tables, nullptr, Terrain{}};
    if (out.arrays.has_value() != out.track.has_value())
        throw std::invalid_argument("rule 15's terrain and each aircraft's track come together");
    if (out.tables && !out.arrays) throw std::invalid_argument("rule 16's tables come with rule 15's terrain");
    if (!out.arrays) return out;
    const auto& [values, origins, airport, cell, sample, horizon] = *out.arrays;
    out.terrain.grids = stack_of(StackTuple{values, origins, airport, cell}, batch);
    out.terrain.track_deg = vector_of(*out.track, batch, "track_deg");
    out.terrain.sample_m = sample;
    out.terrain.horizon_s = horizon;
    if (!(out.terrain.sample_m > 0 && out.terrain.horizon_s > 0))
        throw std::invalid_argument("rule 15's sample and T are positive");
    if (!out.tables) return out;
    const std::vector<Array<std::int16_t>>& tables_of = std::get<0>(*out.tables);
    const double sector_deg = std::get<1>(*out.tables);
    const Array<double>& tiers_m = std::get<2>(*out.tables);
    const std::size_t sectors = static_cast<std::size_t>(std::llround(360.0 / sector_deg));
    if (tiers_m.ndim() != 1 || tiers_m.shape(0) < 1) throw std::invalid_argument("rule 16's tiers are [tiers]");
    if (tables_of.size() != out.terrain.grids.airports)
        throw std::invalid_argument("rule 16: one look-ahead table for each of the batch's grids");
    out.views = std::make_shared<std::vector<terrain::TableView>>();
    for (const Array<std::int16_t>& table : tables_of) {
        require_shape(table, {static_cast<py::ssize_t>(out.terrain.grids.rows),
                              static_cast<py::ssize_t>(out.terrain.grids.cols), static_cast<py::ssize_t>(sectors),
                              tiers_m.shape(0)}, "a look-ahead table");
        out.views->push_back(terrain::TableView{table.data(), out.terrain.grids.cols, sectors,
                                                static_cast<std::size_t>(tiers_m.shape(0)), sector_deg,
                                                tiers_m.data()});
    }
    out.terrain.tables = out.views->data();
    return out;
}

// The heights of a batch (`HeightsArrays`) as the grammar reads them; the arrays must outlive the value.
ReachBatch reach_batch(const HeightsArrays& heights, py::ssize_t b) {
    return ReachBatch{vector_of(std::get<0>(heights), b, "lower"), vector_of(std::get<1>(heights), b, "upper"),
                      vector_of(std::get<2>(heights), b, "angle lowest"),
                      vector_of(std::get<3>(heights), b, "angle steepest")};
}

// One row's inputs (`RowInputs`), checked against the batch of `in_force`; the arrays must outlive the value.
RowInputs row_inputs(const Vocabulary& v, const InForceArrays& in_force, const Array<double>& height_m,
                     const ReachArrays& reach, const Array<std::int64_t>& candidates, const ProcedureArrays& procedure,
                     const Array<double>& e_m, const Array<double>& n_m, const Array<double>& ground_speed_mps,
                     const AirMotion& air, const py::dict& rules, const Terrain& terrain) {
    RowInputs row;
    row.vocabulary = &v;
    row.in_force = in_force_batch(in_force);
    const py::ssize_t b = static_cast<py::ssize_t>(row.in_force.size);
    row.height_m = vector_of(height_m, b, "height_m");
    row.reach_lower_m = vector_of(std::get<0>(reach), b, "reach lower");
    row.reach_upper_m = vector_of(std::get<1>(reach), b, "reach upper");
    row.path_angle_deg = vector_of(std::get<2>(reach), b, "path_angle_deg");
    row.model = ReachModel{std::get<3>(reach), std::get<4>(reach), std::get<5>(reach), std::get<6>(reach)};
    row.candidates = vector_of(candidates, b, "candidates");
    const ProcedureBatch p = procedure_batch(procedure, b);
    row.finals = p.finals;
    row.legs = p.legs;
    row.state = p.state;
    row.e_m = vector_of(e_m, b, "e_m");
    row.n_m = vector_of(n_m, b, "n_m");
    row.ground_speed_mps = vector_of(ground_speed_mps, b, "ground_speed_mps");
    row.air = air;
    row.rules = procedure_rules(rules);
    row.terrain = terrain;
    return row;
}

}  // namespace

PYBIND11_MODULE(_masks_cpp, m) {
    // ---- the constants, which the Python face compares with its own at import
    m.attr("UNCHANGED") = UNCHANGED;
    m.attr("RUNWAY_GO_AROUND") = RUNWAY_GO_AROUND;
    m.attr("COLUMNS") = py::make_tuple(int(RUNWAY), int(HEADING), int(ALTITUDE), int(SPEED));
    m.attr("REACH_ROUNDOFF_M") = REACH_ROUNDOFF_M;
    m.attr("REACH_ROUNDOFF_DEG") = REACH_ROUNDOFF_DEG;
    m.attr("ANGLE_CLASSES") = ANGLE_CLASSES;
    py::tuple broken(BROKEN_COUNT);
    for (int i = 0; i < BROKEN_COUNT; ++i) broken[i] = BROKEN_NAMES[i];
    m.attr("BROKEN_NAMES") = broken;
    py::tuple fields(static_cast<py::size_t>(FINAL_FIELD_COUNT));
    for (int i = 0; i < FINAL_FIELD_COUNT; ++i) fields[i] = FINAL_FIELD_NAMES[i];
    m.attr("FINAL_FIELDS") = fields;
    // The procedure rules by name (MIRROR of `vocabulary.masks.contracts.Rule`; `tests/test_masks_cpp.py` compares).
    py::dict rules;
    for (const auto& [name, rule] : std::initializer_list<std::pair<const char*, Rule>>{
             {"OCS_FLOOR", Rule::OCS_FLOOR}, {"DA_FLOOR", Rule::DA_FLOOR},
             {"NO_CLIMB_BEFORE_JOIN", Rule::NO_CLIMB_BEFORE_JOIN}, {"LPV_CONE", Rule::LPV_CONE}, {"LEGS", Rule::LEGS},
             {"LEGS_FLOOR", Rule::LEGS_FLOOR}, {"REAPPROACH", Rule::REAPPROACH},
             {"INTERCEPT_ANGLE", Rule::INTERCEPT_ANGLE}, {"NO_GO_AROUND_PAST_DA", Rule::NO_GO_AROUND_PAST_DA},
             {"ENTRY_FLOOR_AFTER_GO_AROUND", Rule::ENTRY_FLOOR_AFTER_GO_AROUND},
             {"MISSED_ALTITUDE", Rule::MISSED_ALTITUDE}, {"STRAIGHT_CLIMB", Rule::STRAIGHT_CLIMB},
             {"TERRAIN", Rule::TERRAIN}, {"TERRAIN_TABLE", Rule::TERRAIN_TABLE}})
        rules[name] = static_cast<int>(rule);
    m.attr("RULES") = rules;
    py::tuple leg_fields(static_cast<py::size_t>(LEG_FIELD_COUNT));
    for (int i = 0; i < LEG_FIELD_COUNT; ++i) leg_fields[i] = LEG_FIELD_NAMES[i];
    m.attr("LEG_FIELDS") = leg_fields;

    py::class_<Vocabulary>(m, "Vocabulary", "What the rules read of a spec's words (`grammar.vocabulary`).")
        .def(py::init([](std::vector<double> levels, std::vector<double> bands, std::vector<double> lowers,
                         std::vector<double> widths, std::vector<std::int64_t> class_counts,
                         std::vector<double> heading_relative_deg) {
                 if (class_counts.size() != COLUMN_COUNT)
                     throw std::invalid_argument("class_counts holds one count per column (4)");
                 const std::size_t altitudes = static_cast<std::size_t>(class_counts[ALTITUDE]);
                 if (levels.size() != altitudes || bands.size() != altitudes || lowers.size() != altitudes ||
                     widths.size() != altitudes)
                     throw std::invalid_argument("levels, bands, lowers and widths hold one value per altitude class");
                 if (static_cast<std::int64_t>(heading_relative_deg.size()) != class_counts[HEADING])
                     throw std::invalid_argument("heading_relative_deg holds one angle per heading class");
                 Vocabulary v;
                 v.levels = std::move(levels);
                 v.bands = std::move(bands);
                 v.lowers = std::move(lowers);
                 v.widths = std::move(widths);
                 std::copy(class_counts.begin(), class_counts.end(), v.class_counts);
                 v.heading_relative_deg = std::move(heading_relative_deg);
                 return v;
             }),
             py::arg("levels"), py::arg("bands"), py::arg("lowers"), py::arg("widths"), py::arg("class_counts"),
             py::arg("heading_relative_deg"))
        .def_readonly("levels", &Vocabulary::levels)
        .def_readonly("bands", &Vocabulary::bands);

    // ---- the reach of one step (`reach/reach.hpp`; Python face `vocabulary.reach`). Every array [N], float64.
    m.def("reach_m",
          [](const Array<double>& height_m, const Array<double>& ground_speed_mps, const Array<double>& path_angle_deg,
             double seconds, double normal_accel_max_mps2, double lowest_deg, double steepest_deg) {
              const py::ssize_t n = height_m.ndim() == 1 ? height_m.shape(0) : -1;
              const double* h = vector_of(height_m, n, "height_m");
              const double* v = vector_of(ground_speed_mps, n, "ground_speed_mps");
              const double* g = vector_of(path_angle_deg, n, "path_angle_deg");
              py::array_t<double> lower(n), upper(n);
              for (py::ssize_t i = 0; i < n; ++i) {
                  const reach::Interval r = reach::reach_m(h[i], v[i], g[i], seconds, normal_accel_max_mps2,
                                                           lowest_deg, steepest_deg);
                  lower.mutable_data()[i] = r.lower;
                  upper.mutable_data()[i] = r.upper;
              }
              return py::make_tuple(lower, upper);
          },
          py::arg("height_m"), py::arg("ground_speed_mps"), py::arg("path_angle_deg"), py::arg("seconds"),
          py::arg("normal_accel_max_mps2"), py::arg("lowest_deg"), py::arg("steepest_deg"),
          "(lower, upper) [N]: the heights one step of `seconds` can reach (`reach::reach_m`).");
    m.def("reached_height_m",
          [](const Array<double>& height_m, const Array<double>& ground_speed_mps, const Array<double>& path_angle_deg,
             const Array<double>& angle_deg, double seconds, double normal_accel_max_mps2) {
              const py::ssize_t n = height_m.ndim() == 1 ? height_m.shape(0) : -1;
              const double* h = vector_of(height_m, n, "height_m");
              const double* v = vector_of(ground_speed_mps, n, "ground_speed_mps");
              const double* g = vector_of(path_angle_deg, n, "path_angle_deg");
              const double* a = vector_of(angle_deg, n, "angle_deg");
              py::array_t<double> out(n);
              for (py::ssize_t i = 0; i < n; ++i)
                  out.mutable_data()[i] = reach::reached_height_m(h[i], v[i], g[i], a[i], seconds, normal_accel_max_mps2);
              return out;
          },
          py::arg("height_m"), py::arg("ground_speed_mps"), py::arg("path_angle_deg"), py::arg("angle_deg"),
          py::arg("seconds"), py::arg("normal_accel_max_mps2"),
          "[N]: the height after `seconds` of flying `angle_deg` from `path_angle_deg` (`reach::reached_height_m`).");
    m.def("stop_height_m",
          [](const Array<double>& height_m, const Array<double>& ground_speed_mps, const Array<double>& path_angle_deg,
             double normal_accel_max_mps2) {
              const py::ssize_t n = height_m.ndim() == 1 ? height_m.shape(0) : -1;
              const double* h = vector_of(height_m, n, "height_m");
              const double* v = vector_of(ground_speed_mps, n, "ground_speed_mps");
              const double* g = vector_of(path_angle_deg, n, "path_angle_deg");
              py::array_t<double> out(n);
              for (py::ssize_t i = 0; i < n; ++i)
                  out.mutable_data()[i] = reach::stop_height_m(h[i], v[i], g[i], normal_accel_max_mps2);
              return out;
          },
          py::arg("height_m"), py::arg("ground_speed_mps"), py::arg("path_angle_deg"), py::arg("normal_accel_max_mps2"),
          "[N]: the stop point, where each aircraft ends if it levels off now (`reach::stop_height_m`).");
    m.def("ramp_height_m",
          [](const Array<double>& height_m, const Array<double>& ground_speed_mps, const Array<double>& path_angle_deg,
             const Array<double>& angle_deg, double seconds) {
              const py::ssize_t n = height_m.ndim() == 1 ? height_m.shape(0) : -1;
              const double* h = vector_of(height_m, n, "height_m");
              const double* v = vector_of(ground_speed_mps, n, "ground_speed_mps");
              const double* g = vector_of(path_angle_deg, n, "path_angle_deg");
              const double* a = vector_of(angle_deg, n, "angle_deg");
              py::array_t<double> out(n);
              for (py::ssize_t i = 0; i < n; ++i)
                  out.mutable_data()[i] = reach::ramp_height_m(h[i], v[i], g[i], a[i], seconds);
              return out;
          },
          py::arg("height_m"), py::arg("ground_speed_mps"), py::arg("path_angle_deg"), py::arg("angle_deg"),
          py::arg("seconds"),
          "[N]: the height after the angle law's ramp of `seconds` from `path_angle_deg` to `angle_deg` "
          "(`reach::ramp_height_m`).");
    m.def("angle_interval_deg",
          [](const Array<double>& height_m, const Array<double>& ground_speed_mps, const Array<double>& path_angle_deg,
             double seconds, double normal_accel_max_mps2, double lowest_deg, double steepest_deg,
             const Array<double>& floor_m, const Array<double>& ceiling_m) {
              const py::ssize_t n = height_m.ndim() == 1 ? height_m.shape(0) : -1;
              const double* h = vector_of(height_m, n, "height_m");
              const double* v = vector_of(ground_speed_mps, n, "ground_speed_mps");
              const double* g = vector_of(path_angle_deg, n, "path_angle_deg");
              const double* floor = vector_of(floor_m, n, "floor_m");
              const double* ceiling = vector_of(ceiling_m, n, "ceiling_m");
              py::array_t<double> lowest(n), steepest(n);
              for (py::ssize_t i = 0; i < n; ++i) {
                  const reach::Angles r = reach::angle_interval_deg(h[i], v[i], g[i], seconds, normal_accel_max_mps2,
                                                                    lowest_deg, steepest_deg, floor[i], ceiling[i]);
                  lowest.mutable_data()[i] = r.lowest;
                  steepest.mutable_data()[i] = r.steepest;
              }
              return py::make_tuple(lowest, steepest);
          },
          py::arg("height_m"), py::arg("ground_speed_mps"), py::arg("path_angle_deg"), py::arg("seconds"),
          py::arg("normal_accel_max_mps2"), py::arg("lowest_deg"), py::arg("steepest_deg"), py::arg("floor_m"),
          py::arg("ceiling_m"),
          "(lowest, steepest) [N]: the angles an angle class may say, their ramp and stop point within "
          "[floor_m, ceiling_m] (`reach::angle_interval_deg`; none: +inf, -inf).");
    m.def("step_angles_deg",
          [](const Array<double>& ground_speed_mps, const Array<double>& path_angle_deg, double seconds,
             double normal_accel_max_mps2, double lowest_deg, double steepest_deg) {
              const py::ssize_t n = ground_speed_mps.ndim() == 1 ? ground_speed_mps.shape(0) : -1;
              const double* v = vector_of(ground_speed_mps, n, "ground_speed_mps");
              const double* g = vector_of(path_angle_deg, n, "path_angle_deg");
              py::array_t<double> lowest(n), steepest(n);
              for (py::ssize_t i = 0; i < n; ++i) {
                  const reach::Angles a = reach::step_angles_deg(v[i], g[i], seconds, normal_accel_max_mps2,
                                                                 lowest_deg, steepest_deg);
                  lowest.mutable_data()[i] = a.lowest;
                  steepest.mutable_data()[i] = a.steepest;
              }
              return py::make_tuple(lowest, steepest);
          },
          py::arg("ground_speed_mps"), py::arg("path_angle_deg"), py::arg("seconds"),
          py::arg("normal_accel_max_mps2"), py::arg("lowest_deg"), py::arg("steepest_deg"),
          "(lowest, steepest) [N]: the angles one step may end at (`reach::step_angles_deg`).");

    // ---- the grammar (`masks/grammar/grammar.hpp`; Python face `vocabulary.grammar`)
    m.def("column_words",
          [](const Vocabulary& v, int column, std::int64_t candidates) {
              if (column < 0 || column >= COLUMN_COUNT) throw std::invalid_argument("a column is 0..3");
              const std::int64_t width = column_width(v, column, candidates);
              py::array_t<std::int64_t> out(width);
              for (std::int64_t i = 0; i < width; ++i) out.mutable_data()[i] = column_word(column, i);
              return out;
          },
          py::arg("vocabulary"), py::arg("column"), py::arg("candidates"));

    m.def("check_row",
          [](const Vocabulary& v, bool first, std::int64_t runway, bool go_around, std::int64_t heading,
             std::int64_t altitude, std::int64_t speed, std::int64_t heading_runway, Step step, double said_value,
             std::tuple<double, double, double, double> heights, std::int64_t candidates) {
              const auto [lower, upper, angle_lowest, angle_steepest] = heights;
              const After a = check_row(v, InForce{first, runway, go_around, heading, altitude, speed, heading_runway},
                                        step, said_value, Reach{lower, upper, angle_lowest, angle_steepest},
                                        candidates);
              return py::make_tuple(a.code, a.runway, a.go_around, a.altitude);
          },
          py::arg("vocabulary"), py::arg("first"), py::arg("runway"), py::arg("go_around"), py::arg("heading"),
          py::arg("altitude"), py::arg("speed"), py::arg("heading_runway"), py::arg("step"),
          py::arg("said_value"), py::arg("heights"), py::arg("candidates"),
          "(code, runway, go_around, altitude): the rule broken (0: none) and the words in force after the step.");

    m.def("column_mask",
          [](const Vocabulary& v, const InForceArrays& in_force, const Array<std::int64_t>& said, int column,
             const HeightsArrays& heights, const Array<std::int64_t>& candidates, const MaskList& permitted) {
              if (column < 0 || column >= COLUMN_COUNT) throw std::invalid_argument("a column is 0..3");
              const InForceBatch batch = in_force_batch(in_force);
              const py::ssize_t b = static_cast<py::ssize_t>(batch.size);
              require_shape(said, {b, column}, "said");
              const std::int64_t most = most_of(candidates);
              const BoolMatrix out = column_mask(v, batch, matrix(said), column, reach_batch(heights, b),
                                                 vector_of(candidates, b, "candidates"),
                                                 column_masks(permitted, v, b, most));
              return to_numpy(out);
          },
          py::arg("vocabulary"), py::arg("in_force"), py::arg("said"), py::arg("column"), py::arg("heights"),
          py::arg("candidates"), py::arg("permitted"));

    m.def("runway_after",
          [](const InForceArrays& in_force, const Array<std::int64_t>& word, const Array<std::int64_t>& candidates) {
              const InForceBatch batch = in_force_batch(in_force);
              const py::ssize_t b = static_cast<py::ssize_t>(batch.size);
              const std::int64_t* words = vector_of(word, b, "word");
              const std::int64_t* counts = vector_of(candidates, b, "candidates");
              py::array_t<std::int64_t> runway(b);
              py::array_t<bool> go_around(b);
              for (py::ssize_t i = 0; i < b; ++i) {
                  const RunwayAfter a = runway_after(words[i], batch.at(static_cast<std::size_t>(i)), counts[i]);
                  runway.mutable_data()[i] = a.runway;
                  go_around.mutable_data()[i] = a.go_around;
              }
              return py::make_tuple(runway, go_around);
          },
          py::arg("in_force"), py::arg("word"), py::arg("candidates"),
          "(runway, go_around) in force after each aircraft's runway word.");

    m.def("go_around_bound",
          [](const Vocabulary& v, const Array<std::int64_t>& go_arounds, std::int64_t most,
             std::int64_t most_candidates) {
              const py::ssize_t b = go_arounds.ndim() == 1 ? go_arounds.shape(0) : -1;
              return to_numpy(go_around_bound(v, vector_of(go_arounds, b, "go_arounds"), static_cast<std::size_t>(b),
                                              most, most_candidates));
          },
          py::arg("vocabulary"), py::arg("go_arounds"), py::arg("most"), py::arg("most_candidates"));

    // ---- the procedure masks (`masks/procedure/`; Python face `vocabulary.masks.procedure`)
    m.def("region",
          [](const Array<double>& finals, const Array<double>& e_m, const Array<double>& n_m) {
              if (finals.ndim() != 2 || finals.shape(1) != FINAL_FIELD_COUNT)
                  throw std::invalid_argument("region's finals must have the shape [N, " +
                                              std::to_string(FINAL_FIELD_COUNT) + "], got " + shape_text(finals));
              const py::ssize_t count = finals.shape(0);
              const double* e = vector_of(e_m, count, "e_m");
              const double* n = vector_of(n_m, count, "n_m");
              py::array_t<bool> inside(count);
              py::array_t<double> floor(count), before(count);
              for (py::ssize_t i = 0; i < count; ++i) {
                  const double* f = finals.data() + i * FINAL_FIELD_COUNT;
                  const OnFinal on = on_final(f, e[i], n[i]);
                  inside.mutable_data()[i] = on.inside;
                  floor.mutable_data()[i] = floor_m(f, e[i], n[i]);
                  before.mutable_data()[i] = on.before_threshold_m;
              }
              return py::make_tuple(inside, floor, before);
          },
          py::arg("finals"), py::arg("e_m"), py::arg("n_m"),
          "(inside, floor_m, before_threshold_m): each point i on the final finals[i] — inside its region, the OCS "
          "floor above E (NaN outside), and its distance before the threshold along the course. The masks' own "
          "arithmetic; `vocabulary.masks.procedure.Final.inside`, `Final.floor_m` and `forced_due` read it.");

    m.def("legs_region",
          [](const Array<double>& legs, const Array<double>& e_m, const Array<double>& n_m) {
              if (legs.ndim() != 2 || legs.shape(1) != LEG_FIELD_COUNT)
                  throw std::invalid_argument("legs_region's legs must have the shape [N, " +
                                              std::to_string(LEG_FIELD_COUNT) + "], got " + shape_text(legs));
              const py::ssize_t count = legs.shape(0);
              const double* e = vector_of(e_m, count, "e_m");
              const double* n = vector_of(n_m, count, "n_m");
              py::array_t<bool> inside(count);
              for (py::ssize_t i = 0; i < count; ++i)
                  inside.mutable_data()[i] = on_leg(legs.data() + i * LEG_FIELD_COUNT, e[i], n[i]);
              return inside;
          },
          py::arg("legs"), py::arg("e_m"), py::arg("n_m"),
          "[N] bool: each point i inside the leg legs[i]'s area. The masks' own arithmetic; `vocabulary.masks.procedure.Leg."
          "contains` is its definition, which the tests compare it with.");

    m.def("take_on",
          [](const ProcedureArrays& procedure, const Array<bool>& clear, const Array<bool>& take,
             const Array<double>& e_m, const Array<double>& n_m, const Array<double>& height_m) {
              const py::ssize_t b = std::get<3>(procedure).ndim() == 1 ? std::get<3>(procedure).shape(0) : -1;
              const ProcedureBatch p = procedure_batch(procedure, b);
              const Taken t = take_on(p.finals, p.legs, p.state, vector_of(clear, b, "clear"),
                                      vector_of(take, b, "take"), vector_of(e_m, b, "e_m"), vector_of(n_m, b, "n_m"),
                                      vector_of(height_m, b, "height_m"));
              py::array_t<std::uint64_t> on_legs({b, static_cast<py::ssize_t>(p.finals.width)});
              if (!t.on_legs.empty())
                  std::memcpy(on_legs.mutable_data(), t.on_legs.data(), t.on_legs.size() * sizeof(std::uint64_t));
              return py::make_tuple(to_numpy(t.joined), to_numpy(t.dipped), on_legs);
          },
          py::arg("procedure"), py::arg("clear"), py::arg("take"), py::arg("e_m"), py::arg("n_m"), py::arg("height_m"),
          "(joined, dipped, on_legs) after the row.");

    m.def("procedure_permitted",
          [](const Vocabulary& v, int column, const ProcedureArrays& procedure,
             const Array<std::int64_t>& candidates, const Array<std::int64_t>& runway, const Array<bool>& go_around,
             const Array<double>& e_m, const Array<double>& n_m, const Array<double>& height_m,
             const Array<double>& ground_speed_mps, const Array<std::int64_t>& altitude_in_force,
             const py::dict& rules, const AirArrays& air,
             const TerrainTuple& terrain, const std::optional<Array<double>>& track_deg,
             const std::optional<Array<std::int64_t>>& heading_words, const TablesTuple& tables) {
              const py::ssize_t b = std::get<3>(procedure).ndim() == 1 ? std::get<3>(procedure).shape(0) : -1;
              const ProcedureBatch p = procedure_batch(procedure, b);
              const HeldAir held = held_air(air, b);
              const HeldTerrain ground = held_terrain(terrain, track_deg, b, tables);
              return to_numpy(permitted(v, column, p.finals, p.legs, p.state, vector_of(candidates, b, "candidates"),
                                        vector_of(runway, b, "runway"), vector_of(go_around, b, "go_around"),
                                        vector_of(e_m, b, "e_m"), vector_of(n_m, b, "n_m"),
                                        vector_of(height_m, b, "height_m"),
                                        vector_of(ground_speed_mps, b, "ground_speed_mps"), held.motion,
                                        vector_of(altitude_in_force, b, "altitude_in_force"),
                                        procedure_rules(rules), ground.terrain,
                                        heading_words ? vector_of(*heading_words, b, "heading_words") : nullptr));
          },
          py::arg("vocabulary"), py::arg("column"), py::arg("procedure"), py::arg("candidates"),
          py::arg("runway"), py::arg("go_around"), py::arg("e_m"), py::arg("n_m"), py::arg("height_m"),
          py::arg("ground_speed_mps"), py::arg("altitude_in_force"),
          py::arg("rules"), py::arg("air") = py::none(), py::arg("terrain") = py::none(),
          py::arg("track_deg") = py::none(), py::arg("heading_words") = py::none(), py::arg("tables") = py::none(),
          "[B, words] of the column (heading or altitude) under `ProcedureRules.values()` `rules`; `heading_words`: "
          "None, or the row's "
          "heading words once drawn (rule 15); `air`: None (a ground-referenced "
          "vocabulary) or (airspeed, wind east, wind north) of each aircraft (`AirMotion`); `terrain`, `track_deg`: "
          "None, or rule 15's terrain and each aircraft's track (`Terrain`); `tables`: None, or rule 16's look-ahead "
          "tables (each airport's, in the order of the grids; the sector, deg; the tiers, m).");

    m.def("procedure_bounds",
          [](const Vocabulary& v, const ProcedureArrays& procedure, const Array<std::int64_t>& candidates,
             const Array<std::int64_t>& runway, const Array<bool>& go_around, const Array<double>& e_m,
             const Array<double>& n_m, const Array<double>& height_m, const Array<double>& ground_speed_mps,
             const Array<std::int64_t>& altitude_in_force, const py::dict& rules, const AirArrays& air,
             const TerrainTuple& terrain, const std::optional<Array<double>>& track_deg,
             const std::optional<Array<std::int64_t>>& heading_words, const TablesTuple& tables) {
              const py::ssize_t b = std::get<3>(procedure).ndim() == 1 ? std::get<3>(procedure).shape(0) : -1;
              const ProcedureBatch p = procedure_batch(procedure, b);
              const HeldAir held = held_air(air, b);
              const HeldTerrain ground = held_terrain(terrain, track_deg, b, tables);
              const std::vector<Bounds> out =
                  bounds(v, p.finals, p.legs, p.state, vector_of(candidates, b, "candidates"),
                         vector_of(runway, b, "runway"), vector_of(go_around, b, "go_around"), vector_of(e_m, b, "e_m"),
                         vector_of(n_m, b, "n_m"), vector_of(height_m, b, "height_m"),
                         vector_of(ground_speed_mps, b, "ground_speed_mps"), held.motion,
                         vector_of(altitude_in_force, b, "altitude_in_force"), procedure_rules(rules), ground.terrain,
                         heading_words ? vector_of(*heading_words, b, "heading_words") : nullptr);
              py::array_t<double> floor(b), ceiling(b);
              for (py::ssize_t i = 0; i < b; ++i) {
                  floor.mutable_data()[i] = out[static_cast<std::size_t>(i)].floor_m;
                  ceiling.mutable_data()[i] = out[static_cast<std::size_t>(i)].ceiling_m;
              }
              return py::make_tuple(floor, ceiling);
          },
          py::arg("vocabulary"), py::arg("procedure"), py::arg("candidates"), py::arg("runway"), py::arg("go_around"),
          py::arg("e_m"), py::arg("n_m"), py::arg("height_m"), py::arg("ground_speed_mps"),
          py::arg("altitude_in_force"), py::arg("rules"), py::arg("air") = py::none(), py::arg("terrain") = py::none(),
          py::arg("track_deg") = py::none(), py::arg("heading_words") = py::none(), py::arg("tables") = py::none(),
          "(floor [B], ceiling [B]) m above E: the heights an altitude target may be said at under the altitude "
          "rules (NaN: no bound); the inputs as `procedure_permitted`'s.");

    m.def("procedure_within_reach",
          [](double floor_m, double ceiling_m, double lower_m, double upper_m) {
              const Bounds out = within_reach(Bounds{floor_m, ceiling_m}, lower_m, upper_m);
              return py::make_tuple(out.floor_m, out.ceiling_m);
          },
          py::arg("floor_m"), py::arg("ceiling_m"), py::arg("lower_m"), py::arg("upper_m"),
          "(floor, ceiling) m above E: one aircraft's bounds within its step's reach [lower, upper] (`within_reach`; "
          "NaN: no bound).");

    // ---- rule 16's look-ahead table (`terrain/lookahead.hpp`; Python face `vocabulary.masks.terrain`)
    m.def("lookahead_table",
          [](const Array<double>& values, double cell_m, double sector_deg, const std::vector<double>& tiers_m,
             int threads) {
              if (values.ndim() != 2) throw std::invalid_argument("a terrain grid is [rows, cols], got " +
                                                                  shape_text(values));
              const std::size_t rows = static_cast<std::size_t>(values.shape(0));
              const std::size_t cols = static_cast<std::size_t>(values.shape(1));
              std::vector<std::int16_t> out;
              {
                  py::gil_scoped_release free;
                  out = terrain::lookahead_table(values.data(), rows, cols, cell_m, sector_deg, tiers_m, threads);
              }
              const py::ssize_t sectors = static_cast<py::ssize_t>(std::llround(360.0 / sector_deg));
              Array<std::int16_t> table({static_cast<py::ssize_t>(rows), static_cast<py::ssize_t>(cols), sectors,
                                         static_cast<py::ssize_t>(tiers_m.size())});
              std::memcpy(table.mutable_data(), out.data(), out.size() * sizeof(std::int16_t));
              return table;
          },
          py::arg("values"), py::arg("cell_m"), py::arg("sector_deg"), py::arg("tiers_m"), py::arg("threads"),
          "[rows, cols, sectors, tiers] int16: rule 16's look-ahead table of a grid's `values` [rows, cols] "
          "(`terrain::lookahead_table`), built on `threads` threads.");

    // ---- the masks of a row put together (`masks/compose/compose.hpp`; Python face `prior.speaker`)
    m.def("runway_allowed",
          [](const Vocabulary& v, const InForceArrays& in_force, const Array<double>& height_m,
             const ReachArrays& reach, const Array<std::int64_t>& candidates, const ProcedureArrays& procedure,
             const Array<double>& e_m, const Array<double>& n_m, const Array<double>& ground_speed_mps,
             const py::dict& rules, const MaskList& caller, const AirArrays& air, const TerrainTuple& terrain,
             const std::optional<Array<double>>& track_deg, const TablesTuple& tables) {
              const py::ssize_t batch = static_cast<py::ssize_t>(std::get<0>(in_force).shape(0));
              const HeldAir held = held_air(air, batch);
              const HeldTerrain ground = held_terrain(terrain, track_deg, batch, tables);
              const RowInputs row = row_inputs(v, in_force, height_m, reach, candidates, procedure, e_m, n_m,
                                               ground_speed_mps, held.motion, rules, ground.terrain);
              const py::ssize_t b = static_cast<py::ssize_t>(row.in_force.size);
              return to_numpy(runway_allowed(row, column_masks(caller, v, b, most_of(candidates))));
          },
          py::arg("vocabulary"), py::arg("in_force"), py::arg("height_m"), py::arg("reach"), py::arg("candidates"),
          py::arg("procedure"), py::arg("e_m"), py::arg("n_m"), py::arg("ground_speed_mps"),
          py::arg("rules"), py::arg("caller"), py::arg("air") = py::none(), py::arg("terrain") = py::none(),
          py::arg("track_deg") = py::none(), py::arg("tables") = py::none());

    m.def("later_masks",
          [](const Vocabulary& v, const InForceArrays& in_force, const Array<double>& height_m,
             const ReachArrays& reach, const Array<std::int64_t>& candidates, const ProcedureArrays& procedure,
             const Array<double>& e_m, const Array<double>& n_m, const Array<double>& ground_speed_mps,
             const py::dict& rules, const MaskList& caller, const Array<std::int64_t>& runway_words, const AirArrays& air,
             const TerrainTuple& terrain, const std::optional<Array<double>>& track_deg,
             const std::optional<Array<std::int64_t>>& heading_words, const TablesTuple& tables) {
              const py::ssize_t batch = static_cast<py::ssize_t>(std::get<0>(in_force).shape(0));
              const HeldAir held = held_air(air, batch);
              const HeldTerrain ground = held_terrain(terrain, track_deg, batch, tables);
              const RowInputs row = row_inputs(v, in_force, height_m, reach, candidates, procedure, e_m, n_m,
                                               ground_speed_mps, held.motion, rules, ground.terrain);
              const py::ssize_t b = static_cast<py::ssize_t>(row.in_force.size);
              const std::int64_t most = most_of(candidates);
              const LaterMasks later = later_masks(row, vector_of(runway_words, b, "runway_words"),
                                                   column_masks(caller, v, b, most),
                                                   heading_words ? vector_of(*heading_words, b, "heading_words")
                                                                 : nullptr);
              py::dict procedure_masks, together;
              for (const int c : {HEADING, ALTITUDE}) procedure_masks[py::int_(c)] = to_numpy(later.procedure[c]);
              for (int c = HEADING; c < COLUMN_COUNT; ++c)
                  together[py::int_(c)] = to_numpy(
                      later.together[c] ? *later.together[c]
                                        : BoolMatrix(static_cast<std::size_t>(b),
                                                     static_cast<std::size_t>(column_width(v, c, most)), true));
              auto array = [b](const std::vector<double>& values) {
                  py::array_t<double> out(b);
                  std::copy(values.begin(), values.end(), out.mutable_data());
                  return out;
              };
              return py::make_tuple(procedure_masks, together,
                                    py::make_tuple(array(later.lower_m), array(later.upper_m),
                                                   array(later.angle_lowest_deg), array(later.angle_steepest_deg)));
          },
          py::arg("vocabulary"), py::arg("in_force"), py::arg("height_m"), py::arg("reach"), py::arg("candidates"),
          py::arg("procedure"), py::arg("e_m"), py::arg("n_m"), py::arg("ground_speed_mps"),
          py::arg("rules"), py::arg("caller"), py::arg("runway_words"), py::arg("air") = py::none(),
          py::arg("terrain") = py::none(), py::arg("track_deg") = py::none(), py::arg("heading_words") = py::none(),
          py::arg("tables") = py::none(),
          "({column: [B, words]} the procedure masks, {column: [B, words]} each later column's procedure and caller "
          "masks together, (lower, upper, angle lowest, angle steepest) [B] the levels a level class and the angles an "
          "angle class may say (the procedure's bounds within the reach; the angles whose ramp and stop point stay "
          "within them; NaN no bound) under each aircraft's runway word; `heading_words`: None, or "
          "the row's heading words once drawn (rule 15's floor is then theirs).");

    m.def("column_allowed",
          [](const Vocabulary& v, const InForceArrays& in_force, const Array<std::int64_t>& said, int column,
             const HeightsArrays& heights, const Array<std::int64_t>& candidates, const MaskList& masks) {
              if (column <= RUNWAY || column >= COLUMN_COUNT) throw std::invalid_argument("a later column is 1..3");
              RowInputs row;
              row.vocabulary = &v;
              row.in_force = in_force_batch(in_force);
              const py::ssize_t b = static_cast<py::ssize_t>(row.in_force.size);
              require_shape(said, {b, column}, "said");
              row.candidates = vector_of(candidates, b, "candidates");
              return to_numpy(column_allowed(row, matrix(said), column, reach_batch(heights, b),
                                             column_masks(masks, v, b, most_of(candidates))));
          },
          py::arg("vocabulary"), py::arg("in_force"), py::arg("said"), py::arg("column"), py::arg("heights"),
          py::arg("candidates"), py::arg("masks"),
          "[B, words] the words of a later column every mask permits after the row's words `said`; `heights`: "
          "(lower, upper, angle lowest, angle steepest) [B] the values an altitude word may say "
          "(`later_masks`).");

    m.def("caller_masks",
          [](const Vocabulary& v, const Array<bool>& speed, const Array<bool>& silent,
             const Array<std::int64_t>& pinned, std::int64_t most_candidates) {
              const py::ssize_t b = silent.ndim() == 1 ? silent.shape(0) : -1;
              require_shape(speed, {b, column_width(v, SPEED, most_candidates)}, "speed");
              const auto masks = caller_masks(v, matrix(speed), vector_of(silent, b, "silent"),
                                              vector_of(pinned, b, "pinned"), static_cast<std::size_t>(b),
                                              most_candidates);
              py::dict out;
              for (int c = 0; c < COLUMN_COUNT; ++c)
                  if (masks[c]) out[py::int_(c)] = to_numpy(*masks[c]);
              return out;
          },
          py::arg("vocabulary"), py::arg("speed"), py::arg("silent"), py::arg("pinned"), py::arg("most_candidates"),
          "{column: [B, words]} the caller's constraints of a row (speed, pinned runway, silent rows).");

    // ---- the separation mask (`masks/separation/separation.hpp`; Python face `vocabulary.masks.separation`)
    m.def("established_at",
          [](const Array<double>& final, double course_deg, py::dict rules, const Array<double>& e_m,
             const Array<double>& n_m, const Array<double>& track_deg) {
              require_shape(final, {FINAL_FIELD_COUNT}, "final");
              const py::ssize_t count = e_m.ndim() == 1 ? e_m.shape(0) : -1;
              if (count < 0) throw std::invalid_argument("e_m must be [N], got " + shape_text(e_m));
              const double* e = vector_of(e_m, count, "e_m");
              const double* n = vector_of(n_m, count, "n_m");
              const double* track = vector_of(track_deg, count, "track_deg");
              SeparationRules r{rules["max_angle_deg"].cast<double>(), rules["outer_m"].cast<double>(),
                                rules["outside_scale"].cast<double>(), 0.0};
              std::vector<std::uint8_t> out(static_cast<std::size_t>(count));
              for (py::ssize_t i = 0; i < count; ++i)
                  out[static_cast<std::size_t>(i)] = established_at(final.data(), course_deg, r, e[i], n[i], track[i]);
              return to_numpy(out);
          },
          py::arg("final"), py::arg("course_deg"), py::arg("rules"), py::arg("e_m"), py::arg("n_m"),
          py::arg("track_deg"),
          "[N] each point established on the final (the C++ mirror of `vocabulary.established.established_at`).");

    // ---- the airport's scene (Python face `vocabulary.masks.separation.Context`)
    py::class_<Partners>(m, "PredictedPartners",
                         "The other aircraft of one row predicted at the judged times (`Scene.predict`).")
        .def("__len__", [](const Partners& p) { return p.count; })
        .def("take", [](const Partners& p, const Array<std::int64_t>& index) {
                 const py::ssize_t n = index.ndim() == 1 ? index.shape(0) : -1;
                 const std::vector<std::int64_t> taken = copy_of(index, {n}, "index");
                 std::vector<std::size_t> places;
                 for (const std::int64_t j : taken) {
                     if (j < 0) throw std::out_of_range("a place of a prediction is >= 0");
                     places.push_back(static_cast<std::size_t>(j));
                 }
                 return p.take(places);
             },
             py::arg("index"), "The aircraft `index` (places, in that order) of this prediction (`Partners::take`).")
        .def_property_readonly("e_m", [](const Partners& p) {
            return to_numpy(p.e_m, static_cast<py::ssize_t>(p.count), static_cast<py::ssize_t>(p.times));
        })
        .def_property_readonly("n_m", [](const Partners& p) {
            return to_numpy(p.n_m, static_cast<py::ssize_t>(p.count), static_cast<py::ssize_t>(p.times));
        })
        .def_property_readonly("along_m", [](const Partners& p) {
            return to_numpy(p.along_m, static_cast<py::ssize_t>(p.count), static_cast<py::ssize_t>(p.times));
        })
        .def_property_readonly("established", [](const Partners& p) {
            return to_numpy<std::uint8_t, bool>(p.established, static_cast<py::ssize_t>(p.count),
                                                static_cast<py::ssize_t>(p.times));
        })
        .def_property_readonly("present", [](const Partners& p) {
            return to_numpy<std::uint8_t, bool>(p.present, static_cast<py::ssize_t>(p.count),
                                                static_cast<py::ssize_t>(p.times));
        })
        .def_property_readonly("crossed", [](const Partners& p) {
            return to_numpy<std::uint8_t, bool>(p.crossed, static_cast<py::ssize_t>(p.count),
                                                static_cast<py::ssize_t>(p.times));
        });

    py::class_<Scene, std::shared_ptr<Scene>>(m, "Scene",
                      "What every row of the separation mask at one airport shares: the rules, the judged times, "
                      "the runways and the words' targets.")
        .def(py::init([](const Vocabulary& vocabulary, py::dict rules, const Array<double>& times_s,
                         double elevation_m, const Array<double>& finals, const Array<double>& course_deg,
                         const Array<double>& threshold_clock_m, py::dict words) {
                 const py::ssize_t k = times_s.ndim() == 1 ? times_s.shape(0) : -1;
                 if (k < 1) throw std::invalid_argument("times_s must be [K], K >= 1, got " + shape_text(times_s));
                 Scene s;
                 s.vocabulary = vocabulary;
                 s.times_s = copy_of(times_s, {k}, "times_s");
                 for (std::size_t i = 0; i < s.times_s.size(); ++i)
                     if (!(s.times_s[i] > (i ? s.times_s[i - 1] : 0.0)))
                         throw std::invalid_argument("times_s must increase from above 0");
                 s.rules = SeparationRules{rules["max_angle_deg"].cast<double>(), rules["outer_m"].cast<double>(),
                                           rules["outside_scale"].cast<double>(),
                                           rules["vertical_min_m"].cast<double>(),
                                           rules["speed_control_m"].cast<double>()};
                 s.elevation_m = elevation_m;
                 const py::ssize_t r = finals.ndim() == 2 ? finals.shape(0) : -1;
                 require_shape(finals, {r, FINAL_FIELD_COUNT}, "finals");
                 const double* courses = vector_of(course_deg, r, "course_deg");
                 const double* clocks = vector_of(threshold_clock_m, r, "threshold_clock_m");
                 for (py::ssize_t i = 0; i < r; ++i)
                     s.runways.push_back(
                         RunwayFrame{std::vector<double>(finals.data(i, 0), finals.data(i, 0) + FINAL_FIELD_COUNT),
                                     courses[i], clocks[i]});
                 auto table = [&](const char* name) {
                     const Array<double> a = words[name].cast<Array<double>>();
                     if (a.ndim() != 1 || a.shape(0) < 1)
                         throw std::invalid_argument(std::string(name) + " must be [words + 1], got " + shape_text(a));
                     return std::vector<double>(a.data(), a.data() + a.size());
                 };
                 s.words = WordTargets{table("heading_relative_deg"), table("speed_mps"), table("level_m")};
                 return std::make_shared<Scene>(std::move(s));
             }),
             py::arg("vocabulary"), py::arg("rules"), py::arg("times_s"), py::arg("elevation_m"), py::arg("finals"), py::arg("course_deg"), py::arg("threshold_clock_m"),
             py::arg("words"))
        .def("predict",
             [](const Scene& scene, const Array<double>& at, const Array<double>& track_deg,
                const Array<double>& ground_speed_mps, const Array<double>& vertical_mps,
                const Array<double>& target_mps, const Array<double>& accel_mps2, const Array<std::int64_t>& runway,
                const Array<bool>& go_around) {
                 const py::ssize_t j = at.ndim() == 2 ? at.shape(0) : -1;
                 require_shape(at, {j, 3}, "at");
                 PartnersNow now;
                 now.count = static_cast<std::size_t>(j);
                 for (py::ssize_t i = 0; i < j; ++i) {
                     now.e_m.push_back(at.at(i, 0));
                     now.n_m.push_back(at.at(i, 1));
                     now.height_m.push_back(at.at(i, 2));
                 }
                 now.track_deg = copy_of(track_deg, {j}, "track_deg");
                 now.ground_speed_mps = copy_of(ground_speed_mps, {j}, "ground_speed_mps");
                 now.vertical_mps = copy_of(vertical_mps, {j}, "vertical_mps");
                 now.target_mps = copy_of(target_mps, {j}, "target_mps");
                 now.accel_mps2 = copy_of(accel_mps2, {j}, "accel_mps2");
                 now.runway = copy_of(runway, {j}, "runway");
                 now.go_around = bytes_of(go_around, {j}, "go_around");
                 const auto runways = static_cast<std::int64_t>(scene.runways.size());
                 for (std::int64_t w : now.runway)
                     if (w < -1 || w >= runways) throw std::out_of_range("a runway is not one of the airport's");
                 return scene.predict(now);
             },
             py::arg("at"), py::arg("track_deg"), py::arg("ground_speed_mps"), py::arg("vertical_mps"),
             py::arg("target_mps"), py::arg("accel_mps2"), py::arg("runway"), py::arg("go_around"),
             "The other aircraft at `at` [J, 3] (e, n, MSL height) predicted at the judged times: their tracks, ground "
             "and vertical speeds, speed targets (NaN: the present speed held), speed change rates, runways (-1: none) "
             "and G.");

    // ---- the separation mask's runway column for the speaking rows of a batch (`masks.separation.runway_masks`)
    m.def("separation_runway",
          [](const std::vector<RowJudge*>& judges, const Array<std::int64_t>& rows, const Array<bool>& permitted,
             py::dict later, const Array<double>& height_m) {
              const py::ssize_t b = permitted.ndim() == 2 ? permitted.shape(0) : -1;
              const py::ssize_t w = b >= 0 ? permitted.shape(1) : -1;
              require_shape(permitted, {b, w}, "permitted");
              if (w <= RUNWAY_GO_AROUND_PLACE) throw std::invalid_argument("permitted is not a runway column");
              const double* height = vector_of(height_m, b, "height_m");
              Array<bool> laters[COLUMN_COUNT];
              for (int c = HEADING; c <= SPEED; ++c) {
                  laters[c] = later[py::int_(c)].cast<Array<bool>>();
                  if (laters[c].ndim() != 2 || laters[c].shape(0) != b)
                      throw std::invalid_argument("later masks must be [B, words]");
              }
              const std::size_t count = judges.size();
              if (static_cast<std::size_t>(rows.size()) != count) throw std::invalid_argument("one judge per row");
              const std::vector<std::int64_t> row = copy_of(rows, {static_cast<py::ssize_t>(count)}, "rows");
              py::array_t<bool> out({b, w});
              bool* o = out.mutable_data();
              std::fill(o, o + b * w, true);
              py::array_t<std::uint8_t> states(b);
              std::uint8_t* state = states.mutable_data();
              std::fill(state, state + b, GO_AROUND_NOT_DUE);
              for (std::size_t i = 0; i < count; ++i) {
                  const py::ssize_t k = row[i];
                  if (k < 0 || k >= b) throw std::out_of_range("a row is not in the batch");
                  for (int c = HEADING; c <= SPEED; ++c)
                      if (static_cast<std::size_t>(laters[c].shape(1)) != judges[i]->width(c))
                          throw std::invalid_argument("a later mask is not its column's width");
                  if (!judges[i]->go_around_due(laters[HEADING].data(k, 0), laters[ALTITUDE].data(k, 0),
                                                laters[SPEED].data(k, 0), height[k])) {
                      // in a conflict outside the cutoff, not due: the runway stays (no sidestep), or the
                      // aircraft goes around — only "unchanged" (place 0) and "go-around" where the others permit one
                      if (judges[i]->conflict() &&
                          (permitted.at(k, 0) || permitted.at(k, RUNWAY_GO_AROUND_PLACE))) {
                          std::fill(o + k * w, o + (k + 1) * w, false);
                          o[k * w] = true;
                          o[k * w + RUNWAY_GO_AROUND_PLACE] = true;
                          state[k] = GO_AROUND_HELD;
                      }
                      continue;
                  }
                  if (permitted.at(k, RUNWAY_GO_AROUND_PLACE)) {
                      std::fill(o + k * w, o + (k + 1) * w, false);
                      o[k * w + RUNWAY_GO_AROUND_PLACE] = true;
                      state[k] = GO_AROUND_FORCED;
                  } else {
                      state[k] = GO_AROUND_NOT_PERMITTED;
                  }
              }
              return py::make_tuple(out, states);
          },
          py::arg("judges"), py::arg("rows"), py::arg("permitted"), py::arg("later"), py::arg("height_m"),
          "([B, words] the runway column's mask, [B] what it did: 0 not due, 1 go-around forced, 2 due but not "
          "permitted, 3 held: only 'unchanged' or 'go-around') for the batch's `permitted` [B, words] runway "
          "words of the other masks: row rows[i] by judges[i] (made with the runway word 'unchanged'), with `later` "
          "the other masks of the heading to speed columns under the runway word 'unchanged' by column ([B, words] "
          "each) and `height_m` [B] above E (due where no safe row is found); every word permitted in the other rows.");
    m.attr("GO_AROUND_NOT_DUE") = GO_AROUND_NOT_DUE;
    m.attr("GO_AROUND_FORCED") = GO_AROUND_FORCED;
    m.attr("GO_AROUND_NOT_PERMITTED") = GO_AROUND_NOT_PERMITTED;
    m.attr("GO_AROUND_HELD") = GO_AROUND_HELD;

    // ---- the separation mask of one column for the speaking rows of a batch (`masks.separation.column_masks`)
    m.def("separation_column",
          [](const std::vector<RowJudge*>& judges, const Array<std::int64_t>& rows, int column,
             const Array<std::int64_t>& said, const Array<bool>& permitted, py::dict later, const Array<double>& height_m) {
              if (column < HEADING || column > SPEED) throw std::invalid_argument("not a column after the runway's");
              const py::ssize_t b = permitted.ndim() == 2 ? permitted.shape(0) : -1;
              const py::ssize_t w = b >= 0 ? permitted.shape(1) : -1;
              require_shape(permitted, {b, w}, "permitted");
              require_shape(said, {b, column}, "said");
              const double* height = vector_of(height_m, b, "height_m");
              const std::size_t count = judges.size();
              if (static_cast<std::size_t>(rows.size()) != count) throw std::invalid_argument("one judge per row");
              const std::vector<std::int64_t> row = copy_of(rows, {static_cast<py::ssize_t>(count)}, "rows");
              auto later_of = [&](int c) {
                  const Array<bool> a = later[py::int_(c)].cast<Array<bool>>();
                  if (a.ndim() != 2 || a.shape(0) != b) throw std::invalid_argument("later masks must be [B, words]");
                  return a;
              };
              std::optional<Array<bool>> altitude, speed;
              if (column == HEADING) {
                  altitude = later_of(ALTITUDE);
                  speed = later_of(SPEED);
              }
              py::array_t<bool> out({b, w});
              bool* o = out.mutable_data();
              std::fill(o, o + b * w, true);
              for (std::size_t i = 0; i < count; ++i) {
                  RowJudge& judge = *judges[i];
                  const py::ssize_t k = row[i];
                  if (k < 0 || k >= b) throw std::out_of_range("a row is not in the batch");
                  if (judge.width(column) != static_cast<std::size_t>(w))
                      throw std::invalid_argument("permitted is not the column's width");
                  // the later masks: each its column's width (the C++ reads that many words of a row)
                  const std::tuple<int, const std::optional<Array<bool>>*, const char*> laters[2] = {
                      {ALTITUDE, &altitude, "altitude"}, {SPEED, &speed, "speed"}};
                  for (const auto& [c, mask, name] : laters)
                      if (mask->has_value() && static_cast<std::size_t>((*mask)->shape(1)) != judge.width(c))
                          throw std::invalid_argument(std::string("the later ") + name +
                                                      " mask is not its column's width");
                  const bool* p = permitted.data(k, 0);
                  std::vector<std::uint8_t> mask;
                  if (column == HEADING)
                      mask = judge.heading_column(p, altitude->data(k, 0), speed->data(k, 0), said.at(k, RUNWAY),
                                                  height[k]);
                  else if (column == ALTITUDE)
                      mask = judge.altitude_column(said.at(k, HEADING), p);
                  else
                      mask = judge.speed_column(said.at(k, HEADING), said.at(k, ALTITUDE), p);
                  std::copy(mask.begin(), mask.end(), o + k * w);
              }
              return out;
          },
          py::arg("judges"), py::arg("rows"), py::arg("column"), py::arg("said"), py::arg("permitted"),
          py::arg("later"), py::arg("height_m"),
          "[B, words] the separation mask of `column` (the batch's `said` [B, column] words before it, `permitted` the "
          "other masks' [B, words], `later` the other masks of the later columns by column, `height_m` [B] above E): "
          "row rows[i] by judges[i], every word permitted in the other rows.");

    // ---- the separation mask's row (Python face `vocabulary.masks.separation.RowCheck`)
    py::class_<RowJudge>(m, "RowJudge",
                         "The separation mask's judgement of one row of one commanded aircraft: whether rows are "
                         "lost, its paths kept for the row.")
        .def(py::init([](std::shared_ptr<Scene> scene, const Partners& predicted, std::int64_t runway,
                         const Array<double>& at, double track_deg, double ground_speed_mps, bool go_around,
                         std::tuple<std::int64_t, bool, std::int64_t, std::int64_t, std::int64_t, std::int64_t> in_force,
                         std::tuple<double, double, double, double> heights,
                         std::tuple<double, double, double> motion,
                         const Array<double>& required_m, const Array<bool>& heights_count,
                         const Array<bool>& answered, const Array<double>& wake_m, const Array<bool>& between,
                         const Array<bool>& timed, const Array<double>& timed_required_m,
                         const Array<bool>& timed_heights, const Array<bool>& timed_answered,
                         const Array<bool>& timed_before, const Array<bool>& over_lost, bool as_judged,
                         std::optional<std::tuple<double, double, double>> air) {
                 const auto j = static_cast<py::ssize_t>(predicted.count);
                 const auto k = static_cast<py::ssize_t>(predicted.times);
                 if (runway < 0 || runway >= static_cast<std::int64_t>(scene->runways.size()))
                     throw std::out_of_range("the runway in force is not one of the airport's");
                 require_shape(at, {3}, "at");
                 Partners p = predicted;
                 p.required_m = copy_of(required_m, {j, 8}, "required_m");
                 p.heights_count = bytes_of(heights_count, {j, 8}, "heights_count");
                 p.answered = bytes_of(answered, {j, 8}, "answered");
                 p.wake_m = copy_of(wake_m, {j}, "wake_m");
                 p.between = bytes_of(between, {j, j}, "between");
                 p.timed = bytes_of(timed, {j}, "timed");
                 p.timed_required_m = copy_of(timed_required_m, {j, k, 2}, "timed_required_m");
                 p.timed_heights = bytes_of(timed_heights, {j, k, 2}, "timed_heights");
                 p.timed_answered = bytes_of(timed_answered, {j, k, 2}, "timed_answered");
                 p.timed_before = bytes_of(timed_before, {j, k, 2}, "timed_before");
                 p.over_lost = bytes_of(over_lost, {j, k}, "over_lost");
                 p.as_judged = as_judged;
                 OwnRow own;
                 own.runway = runway;
                 own.e_m = at.at(0);
                 own.n_m = at.at(1);
                 own.height_m = at.at(2);
                 own.track_deg = track_deg;
                 own.ground_speed_mps = ground_speed_mps;
                 own.go_around = go_around;
                 std::tie(own.in_force_runway, own.in_force_go_around, own.heading, own.speed, own.altitude,
                          own.heading_runway) = in_force;
                 std::tie(own.reach_lower_m, own.reach_upper_m, own.reach_angle_lowest_deg,
                          own.reach_angle_steepest_deg) = heights;
                 std::tie(own.accel_mps2, own.turn_rate_deg_s, own.bank_turn_deg_m_s2) = motion;
                 if (air) {
                     OwnAir a;
                     std::tie(a.wind_e_mps, a.wind_n_mps, a.tas_per_ias) = *air;
                     own.air = a;
                 }
                 return RowJudge::of(std::move(scene), own, std::move(p));
             }),
             py::arg("scene"), py::arg("partners"), py::arg("runway"), py::arg("at"), py::arg("track_deg"),
             py::arg("ground_speed_mps"), py::arg("go_around"), py::arg("in_force"), py::arg("heights"),
             py::arg("motion"), py::arg("required_m"), py::arg("heights_count"), py::arg("answered"), py::arg("wake_m"),
             py::arg("between"), py::arg("timed"), py::arg("timed_required_m"), py::arg("timed_heights"),
             py::arg("timed_answered"), py::arg("timed_before"), py::arg("over_lost"), py::arg("as_judged"),
             py::arg("air") = py::none(),
             "in_force: the words in force before the row (runway, go-around, heading, speed, altitude, heading "
             "runway); heights: (lower, upper, angle lowest, angle steepest) the values an altitude word may say "
             "(levels above E, angles in degrees; `later_masks`; "
             "NaN no bound); "
             "air: an air-referenced vocabulary's (wind east m/s, wind north m/s, true airspeed per indicated at its "
             "height), None under a ground-referenced one; "
             "motion: its own (speed change rate m/s², largest turn rate deg/s, g tan(largest bank) deg m/s²); the "
             "rule tables by partner as `masks.separation.Context.rules_of` gives them ([0, 8] without other "
             "aircraft: nothing is judged): the eight cases [J, 8], the wake minimum [J], between [J, J] (leader, "
             "partner), and a departure's by time (timed [J]; [J, K, 2] by judged time and own established; over_lost "
             "[J, K]).")
        .def_property_readonly("speed_first", &RowJudge::speed_first,
                               "The row's order of restriction is speed first (established now, out of a go-around).")
        .def_property_readonly("tier", &RowJudge::tier,
                               "The groups the row's tier frees (1..3), 0 no tier, -1 nothing judged, -2 not asked yet.")
        .def_property_readonly("judged", &RowJudge::judged,
                               "The partners the row judges: those within its reach, and those the wake rule reads.")
        .def_property_readonly("held", &RowJudge::held,
                               "The row is held, heading and height unchanged, the speed free (chosen by the "
                               "heading column).")
        .def("path",
             [](const RowJudge& judge, std::int64_t heading, std::int64_t speed) {
                 const RowJudge::Path way = judge.path(heading, speed);
                 auto array = [](const std::vector<double>& v) {
                     py::array_t<double> out(static_cast<py::ssize_t>(v.size()));
                     std::copy(v.begin(), v.end(), out.mutable_data());
                     return out;
                 };
                 return py::make_tuple(array(way.e_m), array(way.n_m), array(way.track_deg));
             },
             py::arg("heading"), py::arg("speed"),
             "(e_m, n_m, track_deg) [K]: the commanded aircraft's predicted path under (heading, speed) at the judged "
             "times.")
        .def("lost", &RowJudge::lost, py::arg("heading"), py::arg("altitude"), py::arg("speed"))
        ;
    // ---- the speed ramp the separation mask predicts every aircraft with (`masks/primitives/motion.hpp`)
    m.def("ramp_distance", &ramp_distance, py::arg("t"), py::arg("speed"), py::arg("target"), py::arg("accel"));

    m.doc() = "The masks (simulation/vocabulary/cpp/README.md), by category: the grammar, the procedure masks, "
              "their composition, the separation mask.";

}
