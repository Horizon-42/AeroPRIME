// The Python module `vocabulary._masks_cpp`: the masks' computations, called by their Python faces
// (`simulation/vocabulary/grammar.py`, `simulation/vocabulary/masks/procedure.py`, `prior/speaker.py`,
// `simulation/vocabulary/masks/separation.py`). Nothing here keeps state between calls but a `RowJudge`, which keeps the
// paths of one row of the separation mask (its Python face makes one per row and drops it with the row).
//
// Every array comes in as numpy (float64, int64 or bool, C order; another dtype is cast). The binding checks every
// shape here, once, and throws ValueError on a wrong one; the core does not check again. Two groups of arrays travel
// together, as tuples, because the Python side holds them together:
//   in_force  (first [B] bool, runway [B] int64, go_around [B] bool, altitude [B] int64, angle [B] int64)
//             the words in force of each aircraft (`grammar.in_force_arrays`);
//   procedure (finals [B, K, F] float64, joined [B, K] bool, dipped [B, K] bool, cleared [B] bool,
//              entry_low [B, K] float64, legs [B, K, L, G] float64, next [B, K, L] uint64, on_legs [B, K] uint64,
//              reapproach [B] bool, passed [B, K] bool)
//             each aircraft's finals, their legs and its state (`ProcedureMasks.arrays`).
// The procedure rules come in as five arguments: `lateral_horizon_s` (None: rule 4 off), `branches` (rules 5, 6),
// `go_around_rules` (None: rules 7, 8, 10, 11 off; else a dict of `GoAroundRules`' fields, `GoAroundRules.values` in
// Python), `intercept_rules` (None: rule 9 off; else a dict of `InterceptRules`' fields, `InterceptRules.values`) and
// `level_off_horizon_s` (None: rule 12 off).
// A mask of a column comes in as a list of five entries, one per column, each None or a [B, words] bool array.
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
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "masks/grammar/grammar.hpp"
#include "masks/procedure/procedure.hpp"
#include "masks/separation/separation.hpp"
#include "masks/compose/compose.hpp"
#include "masks/primitives/motion.hpp"
#include "masks/separation/speed.hpp"
#include "masks/base/vocabulary.hpp"

namespace py = pybind11;
using namespace masks;

namespace {

template <typename T>
using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;

using InForceArrays = std::tuple<Array<bool>, Array<std::int64_t>, Array<bool>, Array<std::int64_t>, Array<std::int64_t>>;
using ProcedureArrays = std::tuple<Array<double>, Array<bool>, Array<bool>, Array<bool>, Array<double>, Array<double>,
                                   Array<std::uint64_t>, Array<std::uint64_t>, Array<bool>, Array<bool>>;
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
    require_shape(std::get<3>(a), {b}, "in_force altitude");
    require_shape(std::get<4>(a), {b}, "in_force angle");
    return InForceBatch{std::get<0>(a).data(), std::get<1>(a).data(), std::get<2>(a).data(), std::get<3>(a).data(),
                        std::get<4>(a).data(), static_cast<std::size_t>(b)};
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
    require_shape(std::get<9>(a), {batch, width}, "procedure passed");
    return {Finals{finals.data(), static_cast<std::size_t>(batch), static_cast<std::size_t>(width)},
            Legs{legs.data(), std::get<6>(a).data(), static_cast<std::size_t>(batch), static_cast<std::size_t>(width),
                 static_cast<std::size_t>(count)},
            ProcedureState{matrix(std::get<1>(a)), matrix(std::get<2>(a)), std::get<3>(a).data(), matrix(std::get<4>(a)),
                           matrix(std::get<7>(a)), std::get<8>(a).data(), matrix(std::get<9>(a))}};
}

// The procedure rules from their five arguments (the header's note).
ProcedureRules procedure_rules(std::optional<double> lateral_horizon_s, bool branches,
                               const std::optional<py::dict>& go_around, const std::optional<py::dict>& intercept,
                               std::optional<double> level_off_horizon_s) {
    ProcedureRules rules{lateral_horizon_s, branches, std::nullopt, std::nullopt, level_off_horizon_s};
    if (intercept)
        rules.intercept = InterceptRules{(*intercept)["horizon_s"].cast<double>(),
                                         (*intercept)["max_intercept_deg"].cast<double>()};
    if (go_around) {
        const py::dict& g = *go_around;
        rules.go_around = GoAroundRules{g["horizon_s"].cast<double>(), g["gate_beyond_faf_m"].cast<double>(),
                                        g["gate_min_m"].cast<double>(), g["outside_gate_m"].cast<double>(),
                                        g["max_intercept_deg"].cast<double>(), g["straight_to_map"].cast<bool>(),
                                        g["before_da"].cast<bool>(), g["entry_floor"].cast<bool>(),
                                        g["missed_altitude"].cast<bool>(), g["straight_climb"].cast<bool>()};
    }
    return rules;
}

// A list of five column masks, each None or [B, its column's words].
ColumnMasks column_masks(const MaskList& masks, const Vocabulary& v, py::ssize_t batch, std::int64_t most) {
    if (masks.size() != COLUMN_COUNT)
        throw std::invalid_argument("a mask list has one entry per column (5), got " + std::to_string(masks.size()));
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

// One row's inputs (`RowInputs`), checked against the batch of `in_force`; the arrays must outlive the value.
RowInputs row_inputs(const Vocabulary& v, const InForceArrays& in_force, const Array<double>& height_m,
                     const Array<std::int64_t>& candidates, const ProcedureArrays& procedure,
                     const Array<double>& e_m, const Array<double>& n_m, const Array<double>& ground_speed_mps,
                     std::optional<double> lateral_horizon_s, bool branches,
                     const std::optional<py::dict>& go_around_rules, const std::optional<py::dict>& intercept_rules,
                     std::optional<double> level_off_horizon_s) {
    RowInputs row;
    row.vocabulary = &v;
    row.in_force = in_force_batch(in_force);
    const py::ssize_t b = static_cast<py::ssize_t>(row.in_force.size);
    row.height_m = vector_of(height_m, b, "height_m");
    row.candidates = vector_of(candidates, b, "candidates");
    const ProcedureBatch p = procedure_batch(procedure, b);
    row.finals = p.finals;
    row.legs = p.legs;
    row.state = p.state;
    row.e_m = vector_of(e_m, b, "e_m");
    row.n_m = vector_of(n_m, b, "n_m");
    row.ground_speed_mps = vector_of(ground_speed_mps, b, "ground_speed_mps");
    row.rules = procedure_rules(lateral_horizon_s, branches, go_around_rules, intercept_rules, level_off_horizon_s);
    return row;
}

}  // namespace

// One aircraft of the speed mask from Python's (established, along_m, speed, target, threshold_m).
using SpeedTuple = std::tuple<bool, double, double, double, double>;
SpeedAircraft speed_aircraft(const SpeedTuple& t) {
    return SpeedAircraft{std::get<0>(t), std::get<1>(t), std::get<2>(t), std::get<3>(t), std::get<4>(t)};
}

PYBIND11_MODULE(_masks_cpp, m) {
    // ---- the constants, which the Python face compares with its own at import
    m.attr("UNCHANGED") = UNCHANGED;
    m.attr("RUNWAY_GO_AROUND") = RUNWAY_GO_AROUND;
    m.attr("ANGLE_LEVEL") = ANGLE_LEVEL;
    m.attr("COLUMNS") = py::make_tuple(int(RUNWAY), int(HEADING), int(ALTITUDE), int(ANGLE), int(SPEED));
    py::tuple broken(BROKEN_COUNT);
    for (int i = 0; i < BROKEN_COUNT; ++i) broken[i] = BROKEN_NAMES[i];
    m.attr("BROKEN_NAMES") = broken;
    py::tuple fields(static_cast<py::size_t>(FINAL_FIELD_COUNT));
    for (int i = 0; i < FINAL_FIELD_COUNT; ++i) fields[i] = FINAL_FIELD_NAMES[i];
    m.attr("FINAL_FIELDS") = fields;
    py::tuple leg_fields(static_cast<py::size_t>(LEG_FIELD_COUNT));
    for (int i = 0; i < LEG_FIELD_COUNT; ++i) leg_fields[i] = LEG_FIELD_NAMES[i];
    m.attr("LEG_FIELDS") = leg_fields;

    py::class_<Vocabulary>(m, "Vocabulary", "What the rules read of a spec's words (`grammar.vocabulary`).")
        .def(py::init([](std::vector<double> levels, std::vector<double> bands, std::int64_t no_level_off,
                         std::int64_t n_descent, std::int64_t angle_climb, std::vector<std::int64_t> class_counts,
                         std::vector<double> heading_relative_deg, std::vector<double> angle_deg) {
                 if (levels.size() != bands.size() || static_cast<std::int64_t>(levels.size()) != no_level_off + 1)
                     throw std::invalid_argument("levels and bands hold one value per altitude class 0..no_level_off");
                 if (class_counts.size() != COLUMN_COUNT)
                     throw std::invalid_argument("class_counts holds one count per column (5)");
                 if (static_cast<std::int64_t>(heading_relative_deg.size()) != class_counts[HEADING])
                     throw std::invalid_argument("heading_relative_deg holds one angle per heading class");
                 if (static_cast<std::int64_t>(angle_deg.size()) != angle_climb + 1)
                     throw std::invalid_argument("angle_deg holds one angle per angle class 0..angle_climb");
                 Vocabulary v;
                 v.levels = std::move(levels);
                 v.bands = std::move(bands);
                 v.no_level_off = no_level_off;
                 v.n_descent = n_descent;
                 v.angle_climb = angle_climb;
                 std::copy(class_counts.begin(), class_counts.end(), v.class_counts);
                 v.heading_relative_deg = std::move(heading_relative_deg);
                 v.angle_deg = std::move(angle_deg);
                 return v;
             }),
             py::arg("levels"), py::arg("bands"), py::arg("no_level_off"), py::arg("n_descent"), py::arg("angle_climb"),
             py::arg("class_counts"), py::arg("heading_relative_deg"), py::arg("angle_deg"))
        .def_readonly("levels", &Vocabulary::levels)
        .def_readonly("bands", &Vocabulary::bands);

    // ---- the grammar (`masks/grammar/grammar.hpp`; Python face `vocabulary.grammar`)
    m.def("column_words",
          [](const Vocabulary& v, int column, std::int64_t candidates) {
              if (column < 0 || column >= COLUMN_COUNT) throw std::invalid_argument("a column is 0..4");
              const std::int64_t width = column_width(v, column, candidates);
              py::array_t<std::int64_t> out(width);
              for (std::int64_t i = 0; i < width; ++i) out.mutable_data()[i] = column_word(column, i);
              return out;
          },
          py::arg("vocabulary"), py::arg("column"), py::arg("candidates"));

    m.def("check_row",
          [](const Vocabulary& v, bool first, std::int64_t runway, bool go_around, std::int64_t altitude,
             std::int64_t angle, Step step, double height_m, std::int64_t candidates) {
              const After a = check_row(v, InForce{first, runway, go_around, altitude, angle}, step, height_m, candidates);
              return py::make_tuple(a.code, a.runway, a.go_around, a.altitude, a.angle);
          },
          py::arg("vocabulary"), py::arg("first"), py::arg("runway"), py::arg("go_around"), py::arg("altitude"),
          py::arg("angle"), py::arg("step"), py::arg("height_m"), py::arg("candidates"),
          "(code, runway, go_around, altitude, angle): the rule broken (0: none) and the words in force after the step.");

    m.def("column_mask",
          [](const Vocabulary& v, const InForceArrays& in_force, const Array<std::int64_t>& said, int column,
             const Array<double>& height_m, const Array<std::int64_t>& candidates, const MaskList& permitted) {
              if (column < 0 || column >= COLUMN_COUNT) throw std::invalid_argument("a column is 0..4");
              const InForceBatch batch = in_force_batch(in_force);
              const py::ssize_t b = static_cast<py::ssize_t>(batch.size);
              require_shape(said, {b, column}, "said");
              const std::int64_t most = most_of(candidates);
              const BoolMatrix out = column_mask(v, batch, matrix(said), column, vector_of(height_m, b, "height_m"),
                                                 vector_of(candidates, b, "candidates"),
                                                 column_masks(permitted, v, b, most));
              return to_numpy(out);
          },
          py::arg("vocabulary"), py::arg("in_force"), py::arg("said"), py::arg("column"), py::arg("height_m"),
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
              py::array_t<double> floor(count);
              for (py::ssize_t i = 0; i < count; ++i) {
                  const double* f = finals.data() + i * FINAL_FIELD_COUNT;
                  inside.mutable_data()[i] = on_final(f, e[i], n[i]).inside;
                  floor.mutable_data()[i] = floor_m(f, e[i], n[i]);
              }
              return py::make_tuple(inside, floor);
          },
          py::arg("finals"), py::arg("e_m"), py::arg("n_m"),
          "(inside, floor_m): each point i on the final finals[i] — inside its region, and the OCS floor above E "
          "(NaN outside). The masks' own arithmetic; `vocabulary.masks.procedure.Final.inside` and `Final.floor_m` read it.");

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
              return py::make_tuple(to_numpy(t.joined), to_numpy(t.dipped), on_legs, to_numpy(t.passed));
          },
          py::arg("procedure"), py::arg("clear"), py::arg("take"), py::arg("e_m"), py::arg("n_m"), py::arg("height_m"),
          "(joined, dipped, on_legs, passed) after the row.");

    m.def("procedure_permitted",
          [](const Vocabulary& v, int column, const ProcedureArrays& procedure,
             const Array<std::int64_t>& candidates, const Array<std::int64_t>& runway, const Array<bool>& go_around,
             const Array<double>& e_m, const Array<double>& n_m, const Array<double>& height_m,
             const Array<double>& ground_speed_mps, const Array<std::int64_t>& altitude_in_force,
             const Array<std::int64_t>& angle_in_force, std::optional<double> lateral_horizon_s, bool branches,
             const std::optional<py::dict>& go_around_rules, const std::optional<py::dict>& intercept_rules,
             std::optional<double> level_off_horizon_s) {
              const py::ssize_t b = std::get<3>(procedure).ndim() == 1 ? std::get<3>(procedure).shape(0) : -1;
              const ProcedureBatch p = procedure_batch(procedure, b);
              return to_numpy(permitted(v, column, p.finals, p.legs, p.state, vector_of(candidates, b, "candidates"),
                                        vector_of(runway, b, "runway"), vector_of(go_around, b, "go_around"),
                                        vector_of(e_m, b, "e_m"), vector_of(n_m, b, "n_m"),
                                        vector_of(height_m, b, "height_m"),
                                        vector_of(ground_speed_mps, b, "ground_speed_mps"),
                                        vector_of(altitude_in_force, b, "altitude_in_force"),
                                        vector_of(angle_in_force, b, "angle_in_force"),
                                        procedure_rules(lateral_horizon_s, branches, go_around_rules,
                                                        intercept_rules, level_off_horizon_s)));
          },
          py::arg("vocabulary"), py::arg("column"), py::arg("procedure"), py::arg("candidates"),
          py::arg("runway"), py::arg("go_around"), py::arg("e_m"), py::arg("n_m"), py::arg("height_m"),
          py::arg("ground_speed_mps"), py::arg("altitude_in_force"), py::arg("angle_in_force"),
          py::arg("lateral_horizon_s"), py::arg("branches"), py::arg("go_around_rules"), py::arg("intercept_rules"),
          py::arg("level_off_horizon_s"),
          "[B, words] of the column; `lateral_horizon_s`, `branches`, `go_around_rules`, `intercept_rules` and "
          "`level_off_horizon_s` are `ProcedureRules`'.");

    // ---- the masks of a row put together (`masks/compose/compose.hpp`; Python face `prior.speaker`)
    m.def("runway_allowed",
          [](const Vocabulary& v, const InForceArrays& in_force, const Array<double>& height_m,
             const Array<std::int64_t>& candidates, const ProcedureArrays& procedure, const Array<double>& e_m,
             const Array<double>& n_m, const Array<double>& ground_speed_mps, std::optional<double> lateral_horizon_s,
             bool branches, const std::optional<py::dict>& go_around_rules,
             const std::optional<py::dict>& intercept_rules, std::optional<double> level_off_horizon_s,
             const MaskList& caller) {
              const RowInputs row = row_inputs(v, in_force, height_m, candidates, procedure, e_m, n_m,
                                               ground_speed_mps, lateral_horizon_s, branches, go_around_rules,
                                               intercept_rules, level_off_horizon_s);
              const py::ssize_t b = static_cast<py::ssize_t>(row.in_force.size);
              return to_numpy(runway_allowed(row, column_masks(caller, v, b, most_of(candidates))));
          },
          py::arg("vocabulary"), py::arg("in_force"), py::arg("height_m"), py::arg("candidates"),
          py::arg("procedure"), py::arg("e_m"), py::arg("n_m"), py::arg("ground_speed_mps"),
          py::arg("lateral_horizon_s"), py::arg("branches"), py::arg("go_around_rules"), py::arg("intercept_rules"),
          py::arg("level_off_horizon_s"), py::arg("caller"));

    m.def("later_masks",
          [](const Vocabulary& v, const InForceArrays& in_force, const Array<double>& height_m,
             const Array<std::int64_t>& candidates, const ProcedureArrays& procedure, const Array<double>& e_m,
             const Array<double>& n_m, const Array<double>& ground_speed_mps, std::optional<double> lateral_horizon_s,
             bool branches, const std::optional<py::dict>& go_around_rules,
             const std::optional<py::dict>& intercept_rules, std::optional<double> level_off_horizon_s,
             const MaskList& caller, const Array<std::int64_t>& runway_words) {
              const RowInputs row = row_inputs(v, in_force, height_m, candidates, procedure, e_m, n_m,
                                               ground_speed_mps, lateral_horizon_s, branches, go_around_rules,
                                               intercept_rules, level_off_horizon_s);
              const py::ssize_t b = static_cast<py::ssize_t>(row.in_force.size);
              const std::int64_t most = most_of(candidates);
              const LaterMasks later = later_masks(row, vector_of(runway_words, b, "runway_words"),
                                                   column_masks(caller, v, b, most));
              py::dict procedure_masks, together;
              for (const int c : {HEADING, ALTITUDE, ANGLE}) procedure_masks[py::int_(c)] = to_numpy(later.procedure[c]);
              for (int c = HEADING; c < COLUMN_COUNT; ++c)
                  together[py::int_(c)] = to_numpy(
                      later.together[c] ? *later.together[c]
                                        : BoolMatrix(static_cast<std::size_t>(b),
                                                     static_cast<std::size_t>(column_width(v, c, most)), true));
              return py::make_tuple(procedure_masks, together);
          },
          py::arg("vocabulary"), py::arg("in_force"), py::arg("height_m"), py::arg("candidates"),
          py::arg("procedure"), py::arg("e_m"), py::arg("n_m"), py::arg("ground_speed_mps"),
          py::arg("lateral_horizon_s"), py::arg("branches"), py::arg("go_around_rules"), py::arg("intercept_rules"),
          py::arg("level_off_horizon_s"), py::arg("caller"), py::arg("runway_words"),
          "({column: [B, words]} the procedure masks, {column: [B, words]} each later column's procedure and caller "
          "masks together) under each aircraft's runway word.");

    m.def("column_allowed",
          [](const Vocabulary& v, const InForceArrays& in_force, const Array<std::int64_t>& said, int column,
             const Array<double>& height_m, const Array<std::int64_t>& candidates, const MaskList& masks) {
              if (column <= RUNWAY || column >= COLUMN_COUNT) throw std::invalid_argument("a later column is 1..4");
              RowInputs row;
              row.vocabulary = &v;
              row.in_force = in_force_batch(in_force);
              const py::ssize_t b = static_cast<py::ssize_t>(row.in_force.size);
              require_shape(said, {b, column}, "said");
              row.height_m = vector_of(height_m, b, "height_m");
              row.candidates = vector_of(candidates, b, "candidates");
              return to_numpy(column_allowed(row, matrix(said), column, column_masks(masks, v, b, most_of(candidates))));
          },
          py::arg("vocabulary"), py::arg("in_force"), py::arg("said"), py::arg("column"), py::arg("height_m"),
          py::arg("candidates"), py::arg("masks"));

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
                      "What every row of the separation mask at one airport shares: the rules, the judged times, the "
                      "executor's rates, the runways and the words' targets.")
        .def(py::init([](const Vocabulary& vocabulary, py::dict rules, const Array<double>& times_s,
                         double accel_mps2, double turn_rate_deg_s,
                         double elevation_m, const Array<double>& finals, const Array<double>& course_deg,
                         const Array<double>& threshold_clock_m, py::dict words, std::int64_t speed_unspecified) {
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
                 s.accel_mps2 = accel_mps2;
                 s.turn_rate_deg_s = turn_rate_deg_s;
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
                 s.words = WordTargets{table("heading_relative_deg"), table("speed_mps"), table("level_m"),
                                       table("slope")};
                 s.speed_unspecified = speed_unspecified;
                 return std::make_shared<Scene>(std::move(s));
             }),
             py::arg("vocabulary"), py::arg("rules"), py::arg("times_s"), py::arg("accel_mps2"), py::arg("turn_rate_deg_s"),
             py::arg("elevation_m"), py::arg("finals"), py::arg("course_deg"), py::arg("threshold_clock_m"),
             py::arg("words"), py::arg("speed_unspecified"))
        .def("predict",
             [](const Scene& scene, const Array<double>& at, const Array<double>& track_deg,
                const Array<double>& ground_speed_mps, const Array<double>& vertical_mps,
                const Array<double>& target_mps, const Array<std::int64_t>& runway, const Array<bool>& go_around) {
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
                 now.runway = copy_of(runway, {j}, "runway");
                 now.go_around = bytes_of(go_around, {j}, "go_around");
                 const auto runways = static_cast<std::int64_t>(scene.runways.size());
                 for (std::int64_t w : now.runway)
                     if (w < -1 || w >= runways) throw std::out_of_range("a runway is not one of the airport's");
                 return scene.predict(now);
             },
             py::arg("at"), py::arg("track_deg"), py::arg("ground_speed_mps"), py::arg("vertical_mps"),
             py::arg("target_mps"), py::arg("runway"), py::arg("go_around"),
             "The other aircraft at `at` [J, 3] (e, n, MSL height) predicted at the judged times: their tracks, ground "
             "and vertical speeds, speed targets (NaN: the present speed held), runways (-1: none) and G.");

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
                                                laters[ANGLE].data(k, 0), laters[SPEED].data(k, 0), height[k])) {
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
              std::optional<Array<bool>> altitude, angle, speed;
              if (column == HEADING) altitude = later_of(ALTITUDE);
              if (column <= ALTITUDE) {
                  angle = later_of(ANGLE);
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
                  const std::tuple<int, const std::optional<Array<bool>>*, const char*> laters[3] = {
                      {ALTITUDE, &altitude, "altitude"}, {ANGLE, &angle, "angle"}, {SPEED, &speed, "speed"}};
                  for (const auto& [c, mask, name] : laters)
                      if (mask->has_value() && static_cast<std::size_t>((*mask)->shape(1)) != judge.width(c))
                          throw std::invalid_argument(std::string("the later ") + name +
                                                      " mask is not its column's width");
                  const bool* p = permitted.data(k, 0);
                  std::vector<std::uint8_t> mask;
                  if (column == HEADING)
                      mask = judge.heading_column(p, altitude->data(k, 0), angle->data(k, 0), speed->data(k, 0),
                                                  said.at(k, RUNWAY), height[k]);
                  else if (column == ALTITUDE)
                      mask = judge.altitude_column(said.at(k, HEADING), p, angle->data(k, 0), speed->data(k, 0),
                                                   said.at(k, RUNWAY), height[k]);
                  else if (column == ANGLE)
                      mask = judge.angle_column(said.at(k, HEADING), said.at(k, ALTITUDE), p);
                  else
                      mask = judge.speed_column(said.at(k, HEADING), said.at(k, ALTITUDE), said.at(k, ANGLE), p);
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
                         double unspecified_mps, const Array<double>& required_m, const Array<bool>& heights_count,
                         const Array<bool>& answered, const Array<double>& wake_m, const Array<bool>& between) {
                 const auto j = static_cast<py::ssize_t>(predicted.count);
                 if (runway < 0 || runway >= static_cast<std::int64_t>(scene->runways.size()))
                     throw std::out_of_range("the runway in force is not one of the airport's");
                 require_shape(at, {3}, "at");
                 Partners p = predicted;
                 p.required_m = copy_of(required_m, {j, 8}, "required_m");
                 p.heights_count = bytes_of(heights_count, {j, 8}, "heights_count");
                 p.answered = bytes_of(answered, {j, 8}, "answered");
                 p.wake_m = copy_of(wake_m, {j}, "wake_m");
                 p.between = bytes_of(between, {j}, "between");
                 OwnRow own;
                 own.runway = runway;
                 own.e_m = at.at(0);
                 own.n_m = at.at(1);
                 own.height_m = at.at(2);
                 own.track_deg = track_deg;
                 own.ground_speed_mps = ground_speed_mps;
                 own.go_around = go_around;
                 std::tie(own.in_force_runway, own.in_force_go_around, own.heading, own.speed, own.altitude,
                          own.angle) = in_force;
                 own.unspecified_mps = unspecified_mps;
                 return RowJudge::of(std::move(scene), own, std::move(p));
             }),
             py::arg("scene"), py::arg("partners"), py::arg("runway"), py::arg("at"), py::arg("track_deg"),
             py::arg("ground_speed_mps"), py::arg("go_around"), py::arg("in_force"), py::arg("unspecified_mps"),
             py::arg("required_m"), py::arg("heights_count"), py::arg("answered"), py::arg("wake_m"),
             py::arg("between"),
             "in_force: the words in force before the row (runway, go-around, heading, speed, altitude, angle); the "
             "rule tables by partner as `masks.separation.Context.partner_rules` gives them ([0, 8] without other "
             "aircraft: nothing is judged).")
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
        .def("lost", &RowJudge::lost, py::arg("heading"), py::arg("altitude"), py::arg("angle"), py::arg("speed"))
        ;
    // ---- the speed masks, the speed column's separation masks (`masks/separation/speed.hpp`, `masks/primitives/motion.hpp`):
    // the speed-word mask of the rules crossing and least-gap (`masks.speed.speed_check`, `least_gap_check`)
    m.def("speed_word_mask",
          [](int rule, const SpeedTuple& own, const std::optional<SpeedTuple>& leader, double required_m,
             const Array<double>& word_mps, double unspecified_mps, double accel, double speed_control_m) {
              if (word_mps.ndim() != 1) throw std::invalid_argument("word_mps is not one row of speed words");
              const std::vector<double> words(word_mps.data(), word_mps.data() + word_mps.size());
              const SpeedAircraft ahead = leader ? speed_aircraft(*leader) : SpeedAircraft{};
              const SpeedAnswer a = speed_word_mask(rule, speed_aircraft(own), leader ? &ahead : nullptr, required_m,
                                                    words, unspecified_mps, accel, speed_control_m);
              py::array_t<double> gaps(static_cast<py::ssize_t>(a.gaps.size()));
              std::copy(a.gaps.begin(), a.gaps.end(), gaps.mutable_data());
              return py::make_tuple(to_numpy(a.permitted), gaps, a.state, a.fallback, a.held_leader);
          },
          py::arg("rule"), py::arg("own"), py::arg("leader"), py::arg("required_m"), py::arg("word_mps"),
          py::arg("unspecified_mps"), py::arg("accel"), py::arg("speed_control_m"),
          "(permitted [W], gaps [W], state, fallback, held_leader) of the speed column for the commanded aircraft "
          "`own` and its leader (None: none), each (established, along_m, speed, target, threshold_m): rule SPEED_CROSSING "
          "or SPEED_LEAST_GAP; word_mps each speed word's target (place 0 'unchanged', NaN 'unspecified').");
    m.def("ramp_distance", &ramp_distance, py::arg("t"), py::arg("speed"), py::arg("target"), py::arg("accel"));
    m.def("ramp_time", &ramp_time, py::arg("distance"), py::arg("speed"), py::arg("target"), py::arg("accel"));
    m.def("least_gap", &least_gap, py::arg("gap0"), py::arg("crossing"), py::arg("leader_speed"),
          py::arg("leader_target"), py::arg("own_speed"), py::arg("own_target"), py::arg("accel"));
    m.attr("SPEED_CROSSING") = SPEED_CROSSING;
    m.attr("SPEED_LEAST_GAP") = SPEED_LEAST_GAP;
    m.attr("SPEED_NOT_APPLIED") = SPEED_NOT_APPLIED;
    m.attr("SPEED_LEADER_STILL") = SPEED_LEADER_STILL;
    m.attr("SPEED_APPLIED") = SPEED_APPLIED;

    m.doc() = "The masks (simulation/vocabulary/cpp/README.md), by category: the grammar, the procedure masks, "
              "their composition, the separation and speed masks.";

}
