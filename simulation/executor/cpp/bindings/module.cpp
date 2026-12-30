// The Python module `executor._executor_cpp`: the two interfaces, `Single` and `Batch`.
//
// Every array comes in as numpy, float64 or int64 or bool, C order; another dtype is cast. The binding checks every
// shape here, once, and throws ValueError on a wrong one; the core does not check again. The shapes and the meaning of
// every field are in `include/autopilot/types.hpp` and in `cpp/README.md`.
//
// `Batch.cycle` and `Batch.fly_cycles` release the GIL while the core flies, so another Python thread can run.
//
// PYBIND11 IN BRIEF
// pybind11 is a header-only library that writes the glue between C++ and CPython. `PYBIND11_MODULE(name, m)` defines
// the function CPython calls when the module is imported; inside it, `py::class_<T>(m, "T")` exposes a C++ class,
// `.def("f", ...)` a method, `py::arg("x")` names a parameter so Python can pass it by keyword. A lambda in `.def`
// adapts a C++ signature to a Python one (numpy arrays in, dicts of arrays out). pybind11 turns a C++ exception
// into a Python one: std::invalid_argument becomes ValueError.
//
// `py::array_t<T, c_style | forcecast>` accepts any array-like and gives a C-ordered buffer of T, converting the dtype
// if it must. `py::gil_scoped_release` lets other Python threads run while the core computes; the core must then not
// touch any Python object, which it does not.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "autopilot/batch.hpp"
#include "autopilot/frame.hpp"
#include "autopilot/inverse.hpp"
#include "autopilot/laws.hpp"
#include "autopilot/plant.hpp"
#include "autopilot/single.hpp"

namespace py = pybind11;
using namespace autopilot;

namespace {

template <typename T>
using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;

// ---- shape checks at the boundary

std::string shape_text(const py::array& a) {
    std::string text = "[";
    for (py::ssize_t i = 0; i < a.ndim(); ++i) text += (i ? ", " : "") + std::to_string(a.shape(i));
    return text + "]";
}

// `shape`: -1 takes any length at that axis.
template <typename T>
void require_shape(const Array<T>& a, std::vector<py::ssize_t> shape, const char* name) {
    bool ok = a.ndim() == static_cast<py::ssize_t>(shape.size());
    for (std::size_t i = 0; ok && i < shape.size(); ++i) ok = shape[i] < 0 || a.shape(i) == shape[i];
    if (!ok) {
        std::string wanted = "[";
        for (std::size_t i = 0; i < shape.size(); ++i)
            wanted += (i ? ", " : "") + (shape[i] < 0 ? std::string("*") : std::to_string(shape[i]));
        throw std::invalid_argument(std::string(name) + " must have the shape " + wanted + "], got " + shape_text(a));
    }
}

template <std::size_t N>
std::array<double, N> row(const Array<double>& a, py::ssize_t i) {
    std::array<double, N> out;
    std::memcpy(out.data(), a.data() + i * static_cast<py::ssize_t>(N), N * sizeof(double));
    return out;
}

Chart chart_row(const Array<double>& charts, py::ssize_t i) {
    const double* c = charts.data() + i * 4;
    return Chart{c[0], c[1], c[2], c[3]};
}

// `runways`: [C, RUNWAY_FIELDS] starting at `data`.
std::vector<Runway> runway_rows(const double* data, py::ssize_t candidates) {
    std::vector<Runway> out;
    out.reserve(static_cast<std::size_t>(candidates));
    for (py::ssize_t c = 0; c < candidates; ++c) {
        const double* r = data + c * RUNWAY_FIELDS;
        out.push_back(Runway{r[0], r[1], r[2], r[3], r[4], r[5], r[6]});
    }
    return out;
}

// ---- results back to Python

py::dict kin_dict(const Kin& k) {
    py::dict out;
    out["e_m"] = k.e_m;
    out["n_m"] = k.n_m;
    out["height_m"] = k.height_m;
    out["speed_mps"] = k.speed_mps;
    out["track_deg"] = k.track_deg;
    out["gamma_rad"] = k.gamma_rad;
    out["ground_speed_mps"] = k.ground_speed_mps;
    out["mass_kg"] = k.mass_kg;
    return out;
}

// The `frame.Kinematics` field names, each a [B] float64 array.
py::dict kins_dict(const std::vector<Kin>& kins) {
    const auto b = static_cast<py::ssize_t>(kins.size());
    Array<double> e(b), n(b), h(b), v(b), track(b), gamma(b), ground(b), mass(b);
    for (py::ssize_t i = 0; i < b; ++i) {
        const Kin& k = kins[static_cast<std::size_t>(i)];
        e.mutable_at(i) = k.e_m;
        n.mutable_at(i) = k.n_m;
        h.mutable_at(i) = k.height_m;
        v.mutable_at(i) = k.speed_mps;
        track.mutable_at(i) = k.track_deg;
        gamma.mutable_at(i) = k.gamma_rad;
        ground.mutable_at(i) = k.ground_speed_mps;
        mass.mutable_at(i) = k.mass_kg;
    }
    py::dict out;
    out["e_m"] = e;
    out["n_m"] = n;
    out["height_m"] = h;
    out["speed_mps"] = v;
    out["track_deg"] = track;
    out["gamma_rad"] = gamma;
    out["ground_speed_mps"] = ground;
    out["mass_kg"] = mass;
    return out;
}

// The core's vector must fill the shape exactly; a mismatch is a bug of the core, never of the caller.
void require_size(std::size_t have, py::ssize_t want, const char* what) {
    if (static_cast<py::ssize_t>(have) != want)
        throw std::logic_error(std::string("the core gave ") + std::to_string(have) + " values for " + what + ", not " +
                               std::to_string(want));
}

template <typename T, typename Source>
py::array_t<T> to_array(const std::vector<Source>& values, std::vector<py::ssize_t> shape) {
    py::array_t<T> out(shape);
    require_size(values.size(), out.size(), "an array");
    T* dst = out.mutable_data();
    for (std::size_t i = 0; i < values.size(); ++i) dst[i] = static_cast<T>(values[i]);
    return out;
}

// `shape`: the leading axes; the state's 7 is appended.
py::array_t<double> states_array(const std::vector<State>& states, std::vector<py::ssize_t> shape) {
    shape.push_back(STATE_SIZE);
    py::array_t<double> out(shape);
    require_size(states.size() * STATE_SIZE, out.size(), "the states");
    std::memcpy(out.mutable_data(), states.data(), states.size() * sizeof(State));
    return out;
}

// `executor.Flown`'s fields by name: the Python side builds the dataclass with torch.from_numpy.
py::dict flown_dict(const Flown& f) {
    const py::ssize_t b = f.flights, t = f.rows;
    require_size(f.limits.size(), static_cast<py::ssize_t>(LIMIT_COUNT) * b * t, "the limits");
    require_size(f.modes.size(), static_cast<py::ssize_t>(MODE_COUNT) * b * t, "the modes");
    py::dict limits, modes;
    for (std::size_t k = 0; k < LIMIT_COUNT; ++k) {
        std::vector<std::uint8_t> plane(f.limits.begin() + static_cast<std::ptrdiff_t>(k * b * t),
                                        f.limits.begin() + static_cast<std::ptrdiff_t>((k + 1) * b * t));
        limits[py::str(std::string(LIMIT_NAMES[k]))] = to_array<bool>(plane, {b, t});
    }
    for (std::size_t k = 0; k < MODE_COUNT; ++k) {
        std::vector<std::uint8_t> plane(f.modes.begin() + static_cast<std::ptrdiff_t>(k * b * t),
                                        f.modes.begin() + static_cast<std::ptrdiff_t>((k + 1) * b * t));
        modes[py::str(std::string(MODE_NAMES[k]))] = to_array<bool>(plane, {b, t});
    }
    py::dict out;
    out["states"] = to_array<double>(f.states, {b, t + 1, STATE_SIZE});
    out["commands"] = to_array<double>(f.commands, {b, t, 3});
    out["actuators"] = to_array<double>(f.actuators, {b, t + 1, 3});
    out["wanted"] = to_array<double>(f.wanted, {b, t, 3});
    out["limits"] = limits;
    out["modes"] = modes;
    out["runway"] = to_array<std::int64_t>(f.runway, {b, t});
    out["done_cycle"] = to_array<std::int64_t>(f.done_cycle, {b});
    out["sentence_s"] = to_array<double>(f.sentence_s, {b, t});
    out["cycle_s"] = f.cycle_s;
    return out;
}

// ---- inputs from Python

// Flight indices into a batch of `size` (`Executor.take`): one or more, each in [0, size).
std::vector<std::int64_t> flight_indices(const Array<std::int64_t>& flights, std::int64_t size, const char* name) {
    require_shape(flights, {-1}, name);
    std::vector<std::int64_t> out(flights.data(), flights.data() + flights.shape(0));
    if (out.empty()) throw std::invalid_argument(std::string(name) + " must name one or more flights");
    for (std::int64_t f : out)
        if (f < 0 || f >= size)
            throw std::invalid_argument(std::string(name) + " names flight " + std::to_string(f) + " of a batch of " +
                                        std::to_string(size));
    return out;
}

void require_threads(int threads) {
    if (threads < 1) throw std::invalid_argument("threads must be 1 or more, got " + std::to_string(threads));
}

// [B] words of one cycle. A struct of its own: pybind11/stl.h would turn a bare std::vector into a list.
struct WordsBatch {
    std::vector<WordsNow> rows;
};

// One flight's words, its altitude word an angle or a level: both a number is refused by name. Both NaN is a flight
// with no altitude word yet (a batch's flight before its first step, not flown); the law refuses it if flown.
WordsNow checked(const WordsNow& w) {
    if (!std::isnan(w.angle_deg) && !std::isnan(w.level_m))
        throw std::invalid_argument("an altitude word in force is an angle or a level, not both: angle_deg and level_m "
                                    "are both numbers");
    return w;
}

// [B] words from the `sentence.WordsNow` fields as numpy arrays.
WordsBatch words_batch(const Array<std::int64_t>& runway, const Array<bool>& go_around,
                       const Array<double>& heading_rel_deg, const Array<double>& angle_deg,
                       const Array<double>& level_m, const Array<double>& speed_mps,
                       const Array<std::int64_t>& issued_step) {
    const py::ssize_t b = runway.ndim() == 1 ? runway.shape(0) : -1;
    require_shape(runway, {-1}, "runway");
    require_shape(go_around, {b}, "go_around");
    require_shape(heading_rel_deg, {b}, "heading_rel_deg");
    require_shape(angle_deg, {b}, "angle_deg");
    require_shape(level_m, {b}, "level_m");
    require_shape(speed_mps, {b}, "speed_mps");
    require_shape(issued_step, {b, COLUMN_COUNT}, "issued_step");
    std::vector<WordsNow> out(static_cast<std::size_t>(b));
    for (py::ssize_t i = 0; i < b; ++i) {
        WordsNow& w = out[static_cast<std::size_t>(i)];
        w.runway = runway.at(i);
        w.go_around = go_around.at(i);
        w.heading_rel_deg = heading_rel_deg.at(i);
        w.angle_deg = angle_deg.at(i);
        w.level_m = level_m.at(i);
        w.speed_mps = speed_mps.at(i);
        for (py::ssize_t c = 0; c < COLUMN_COUNT; ++c) w.issued_step[static_cast<std::size_t>(c)] = issued_step.at(i, c);
        checked(w);
    }
    return WordsBatch{std::move(out)};
}

// [B] flight setups from the arrays of `FlightInputs`, `AirportCharts`, `Runways` and the executor's arguments.
std::vector<FlightSetup> setups(const Array<double>& initial_state, const Array<double>& aero_params,
                                const Array<double>& frame_params, const Array<double>& max_thrust_n,
                                const Array<double>& bypass_ratio, const Array<double>& charts,
                                const Array<double>& runways, const Array<double>& time_limit_s,
                                const Array<std::int64_t>& start_cycle, const Array<double>& start_utc_s,
                                const std::vector<std::shared_ptr<const WindGrid>>& winds,
                                const std::vector<std::shared_ptr<const Ground>>& grounds) {
    const py::ssize_t b = initial_state.ndim() == 2 ? initial_state.shape(0) : -1;
    require_shape(initial_state, {-1, STATE_SIZE}, "initial_state");
    require_shape(aero_params, {b, 6}, "aero_params");
    require_shape(frame_params, {b, 4}, "frame_params");
    require_shape(max_thrust_n, {b}, "max_thrust_n");
    require_shape(bypass_ratio, {b}, "bypass_ratio");
    require_shape(charts, {b, 4}, "charts");
    require_shape(runways, {b, -1, RUNWAY_FIELDS}, "runways");
    require_shape(time_limit_s, {b}, "time_limit_s");
    require_shape(start_cycle, {b}, "start_cycle");
    require_shape(start_utc_s, {b}, "start_utc_s");
    if (!winds.empty() && static_cast<py::ssize_t>(winds.size()) != b)
        throw std::invalid_argument("winds: one wind field per flight, or none (no wind), got " +
                                    std::to_string(winds.size()) + " for " + std::to_string(b) + " flights");
    if (static_cast<py::ssize_t>(grounds.size()) != b)
        throw std::invalid_argument("grounds: one airport ground per flight, got " + std::to_string(grounds.size()) +
                                    " for " + std::to_string(b) + " flights");
    const py::ssize_t candidates = runways.shape(1);
    std::vector<FlightSetup> out;
    out.reserve(static_cast<std::size_t>(b));
    for (py::ssize_t i = 0; i < b; ++i) {
        out.push_back(FlightSetup{row<STATE_SIZE>(initial_state, i), row<6>(aero_params, i), row<4>(frame_params, i),
                                  max_thrust_n.at(i), bypass_ratio.at(i), chart_row(charts, i),
                                  runway_rows(runways.data() + i * candidates * RUNWAY_FIELDS, candidates),
                                  time_limit_s.at(i), start_cycle.at(i),
                                  start_utc_s.at(i), winds.empty() ? nullptr : winds[static_cast<std::size_t>(i)],
                                  grounds[static_cast<std::size_t>(i)]});
    }
    return out;
}

}  // namespace

PYBIND11_MODULE(_executor_cpp, m) {
    m.doc() = "The executor in C++: Single (one flight) and Batch (many flights on one clock). "
              "Data structures: simulation/executor/cpp/README.md.";

    // ---- names the Python side reads back
    m.attr("LIMITS") = py::make_tuple(std::string(LIMIT_NAMES[0]), std::string(LIMIT_NAMES[1]),
                                      std::string(LIMIT_NAMES[2]), std::string(LIMIT_NAMES[3]),
                                      std::string(LIMIT_NAMES[4]), std::string(LIMIT_NAMES[5]),
                                      std::string(LIMIT_NAMES[6]));
    m.attr("MODES") = py::make_tuple(std::string(MODE_NAMES[0]));
    static_assert(LIMIT_COUNT == 7 && MODE_COUNT == 1, "update the LIMITS / MODES tuples above");

    // ---- free functions: the parts a behaviour test checks against their Python originals
    m.def("max_thrust_share", &max_thrust_share, py::arg("bypass_ratio"), py::arg("tas_mps"), py::arg("altitude_m"),
          "OpenAP's maximum thrust as a share of the static maximum (aircraft.openap_performance.max_thrust_share).");
    m.def("read_states",
          [](const Array<double>& states, const Array<double>& charts) {
              // [B, K, 7] states of B flights, each read in its own chart ([B, 4]): the frame.Kinematics fields [B, K].
              require_shape(states, {-1, -1, STATE_SIZE}, "states");
              require_shape(charts, {states.shape(0), 4}, "charts");
              const py::ssize_t b = states.shape(0), k = states.shape(1);
              std::vector<Kin> kins;
              kins.reserve(static_cast<std::size_t>(b * k));
              for (py::ssize_t i = 0; i < b; ++i) {
                  const Chart chart = chart_row(charts, i);
                  for (py::ssize_t j = 0; j < k; ++j) kins.push_back(read_state(row<STATE_SIZE>(states, i * k + j), chart));
              }
              const py::dict flat = kins_dict(kins);
              py::dict out;
              for (auto item : flat) out[item.first] = item.second.attr("reshape")(b, k);
              return out;
          },
          py::arg("states"), py::arg("charts"), "Geodetic rows read in their airport frames (frame.read_state).");

    // ---- Plant: the dynamics alone, for a caller that flies its own commands (the optimizer's replay)
    py::class_<Plant>(m, "Plant", "One airframe in one chart (plant.hpp); it holds no flight state.")
        .def(py::init<const Aero&, const FrameParams&, double, const Actuators&, double>(), py::kw_only(),
             py::arg("aero"), py::arg("frame"), py::arg("max_thrust_n"), py::arg("time_constants_s"),
             py::arg("thrust_up_time_constant_s"))
        .def("step",
             [](const Plant& plant, const State& state, const Actuators& actuators, const Actuators& command,
                double duration_s, const std::array<double, 2>& wind) {
                 const Plant::Step s = plant.step(state, actuators, command, duration_s, wind);
                 return py::make_tuple(s.state, s.actuators);
             },
             py::kw_only(), py::arg("state"), py::arg("actuators"), py::arg("command"), py::arg("duration_s"),
             py::arg("wind") = std::array<double, 2>{0.0, 0.0},
             "(state, actuators) after `duration_s` under `command`, in RK4 steps of at most INTEGRATOR_DT_S; NaN "
             "but the mass when the dynamics leave the real numbers (Plant::step).");

    // ---- Config: every field required, by keyword
    py::class_<Config>(m, "Config", "The executor's parameters and the spec values its laws read (types.hpp).")
        .def(py::init([](double cycle_s, double bank_rate_deg_s, std::array<double, 3> time_constants_s,
                         double bank_error_gain, double bank_max_deg, double normal_accel_max_mps2,
                         double speed_floor_stall_ratio, double turn_rate_max_deg_s,
                         double longitudinal_accel_max_mps2, double thrust_up_time_constant_s,
                         double go_around_bank_max_deg, double capture_accel_mps2, double step_s,
                         double descent_angle_max_deg, double climb_angle_max_deg, double lined_up_deg,
                         bool air_frame) {
                 return Config{cycle_s, bank_rate_deg_s, time_constants_s, bank_error_gain, bank_max_deg,
                               normal_accel_max_mps2, speed_floor_stall_ratio, turn_rate_max_deg_s,
                               longitudinal_accel_max_mps2, thrust_up_time_constant_s, go_around_bank_max_deg,
                               capture_accel_mps2, step_s, descent_angle_max_deg, climb_angle_max_deg, lined_up_deg,
                               air_frame};
             }),
             py::kw_only(), py::arg("cycle_s"), py::arg("bank_rate_deg_s"), py::arg("time_constants_s"),
             py::arg("bank_error_gain"), py::arg("bank_max_deg"), py::arg("normal_accel_max_mps2"),
             py::arg("speed_floor_stall_ratio"), py::arg("turn_rate_max_deg_s"),
             py::arg("longitudinal_accel_max_mps2"), py::arg("thrust_up_time_constant_s"),
             py::arg("go_around_bank_max_deg"), py::arg("capture_accel_mps2"), py::arg("step_s"),
             py::arg("descent_angle_max_deg"),
             py::arg("climb_angle_max_deg"), py::arg("lined_up_deg"), py::arg("air_frame"))
        .def_readonly("cycle_s", &Config::cycle_s)
        .def_readonly("bank_rate_deg_s", &Config::bank_rate_deg_s)
        .def_readonly("time_constants_s", &Config::time_constants_s)
        .def_readonly("bank_error_gain", &Config::bank_error_gain)
        .def_readonly("bank_max_deg", &Config::bank_max_deg)
        .def_readonly("normal_accel_max_mps2", &Config::normal_accel_max_mps2)
        .def_readonly("speed_floor_stall_ratio", &Config::speed_floor_stall_ratio)
        .def_readonly("turn_rate_max_deg_s", &Config::turn_rate_max_deg_s)
        .def_readonly("longitudinal_accel_max_mps2", &Config::longitudinal_accel_max_mps2)
        .def_readonly("thrust_up_time_constant_s", &Config::thrust_up_time_constant_s)
        .def_readonly("go_around_bank_max_deg", &Config::go_around_bank_max_deg)
        .def_readonly("capture_accel_mps2", &Config::capture_accel_mps2)
        .def_readonly("step_s", &Config::step_s)
        .def_readonly("descent_angle_max_deg", &Config::descent_angle_max_deg)
        .def_readonly("climb_angle_max_deg", &Config::climb_angle_max_deg)
        .def_readonly("lined_up_deg", &Config::lined_up_deg)
        .def_readonly("air_frame", &Config::air_frame);

    // ---- Ground: one airport's ground (the terrain grid's `top_msl` layer), shared by its flights
    py::class_<Ground, std::shared_ptr<Ground>>(m, "Ground",
                                                "One airport's ground (types.hpp, vocabulary.terrain.TerrainGrid.top_msl).")
        .def(py::init([](const Array<double>& values, double origin_e_m, double origin_n_m, double cell_m) {
                 if (values.ndim() != 2) throw std::invalid_argument("a ground is [rows, cols], got " +
                                                                      shape_text(values));
                 if (!(cell_m > 0)) throw std::invalid_argument("a ground's cell is positive");
                 auto out = std::make_shared<Ground>();
                 out->values.assign(values.data(), values.data() + values.size());
                 out->grid = terrain::GridView{out->values.data(), origin_e_m, origin_n_m, cell_m,
                                               static_cast<std::size_t>(values.shape(0)),
                                               static_cast<std::size_t>(values.shape(1))};
                 return out;
             }),
             py::arg("values"), py::arg("origin_e_m"), py::arg("origin_n_m"), py::arg("cell_m"))
        .def("at", [](const Ground& g, double e_m, double n_m) { return g.grid.at(e_m, n_m); }, py::arg("e_m"),
             py::arg("n_m"), "The ground (m MSL) of the cell under (e, n); -inf outside the grid.");

    // ---- WindGrid: one airport's wind field, shared by its flights
    py::class_<WindGrid, std::shared_ptr<WindGrid>>(m, "WindGrid", "One airport's wind field (types.hpp, wind.WindField).")
        .def(py::init([](double t0_utc_s, double dt_s, double h0_m, double dh_m, const Array<double>& east,
                         const Array<double>& north) {
                 require_shape(east, {-1, -1}, "east");
                 require_shape(north, {east.shape(0), east.shape(1)}, "north");
                 if (east.shape(0) < 2 || east.shape(1) < 2)
                     throw std::invalid_argument("a wind field needs two or more times and heights");
                 const auto n = static_cast<std::size_t>(east.shape(0) * east.shape(1));
                 return std::make_shared<WindGrid>(WindGrid{t0_utc_s, dt_s, h0_m, dh_m, east.shape(0), east.shape(1),
                                                            std::vector<double>(east.data(), east.data() + n),
                                                            std::vector<double>(north.data(), north.data() + n)});
             }),
             py::kw_only(), py::arg("t0_utc_s"), py::arg("dt_s"), py::arg("h0_m"), py::arg("dh_m"), py::arg("east"),
             py::arg("north"))
        .def("at", &WindGrid::at, py::arg("utc_s"), py::arg("height_m"),
             "(east, north) m/s, bilinear; ValueError where no wind is known.");

    // ---- WordsNow: one flight's words of one cycle, by keyword
    py::class_<WordsNow>(m, "WordsNow", "One flight's words in force at one cycle (sentence.WordsNow, one row).")
        .def(py::init([](std::int64_t runway, bool go_around, double heading_rel_deg, double angle_deg,
                         double level_m, double speed_mps, std::array<std::int64_t, COLUMN_COUNT> issued_step) {
                 return checked(WordsNow{runway, go_around, heading_rel_deg, angle_deg, level_m, speed_mps,
                                         issued_step});
             }),
             py::kw_only(), py::arg("runway"), py::arg("go_around"), py::arg("heading_rel_deg"), py::arg("angle_deg"),
             py::arg("level_m"), py::arg("speed_mps"), py::arg("issued_step"))
        .def_readonly("runway", &WordsNow::runway)
        .def_readonly("go_around", &WordsNow::go_around)
        .def_readonly("heading_rel_deg", &WordsNow::heading_rel_deg)
        .def_readonly("angle_deg", &WordsNow::angle_deg)
        .def_readonly("level_m", &WordsNow::level_m)
        .def_readonly("speed_mps", &WordsNow::speed_mps)
        .def_readonly("issued_step", &WordsNow::issued_step);

    // ---- WordsBatch: [B] words of one cycle, from the `sentence.WordsNow` tensors as numpy
    py::class_<WordsBatch>(m, "WordsBatch", "The words in force at one cycle, one row per flight.")
        .def(py::init(&words_batch), py::kw_only(), py::arg("runway"), py::arg("go_around"),
             py::arg("heading_rel_deg"), py::arg("angle_deg"), py::arg("level_m"), py::arg("speed_mps"),
             py::arg("issued_step"))
        .def("__len__", [](const WordsBatch& w) { return w.rows.size(); });

    // ---- Single: one flight
    py::class_<Single>(m, "Single", "One flight, one cycle at a time (single.SingleExecutor).")
        .def(py::init([](const Config& config, const Array<double>& initial_state, const Array<double>& aero_params,
                         const Array<double>& frame_params, double max_thrust_n, double bypass_ratio,
                         const Array<double>& chart, const Array<double>& runways,
                         double time_limit_s, double reserve_s,
                         double start_utc_s, std::shared_ptr<const WindGrid> wind,
                         std::shared_ptr<const Ground> ground) {
                 require_shape(initial_state, {STATE_SIZE}, "initial_state");
                 require_shape(aero_params, {6}, "aero_params");
                 require_shape(frame_params, {4}, "frame_params");
                 require_shape(chart, {4}, "chart");
                 require_shape(runways, {-1, RUNWAY_FIELDS}, "runways");
                 FlightSetup setup{row<STATE_SIZE>(initial_state, 0), row<6>(aero_params, 0),
                                   row<4>(frame_params, 0), max_thrust_n, bypass_ratio, chart_row(chart, 0),
                                   runway_rows(runways.data(), runways.shape(0)), time_limit_s, 0, start_utc_s, std::move(wind), std::move(ground)};
                 return Single(config, std::move(setup), reserve_s);
             }),
             py::arg("config"), py::kw_only(), py::arg("initial_state"), py::arg("aero_params"),
             py::arg("frame_params"), py::arg("max_thrust_n"), py::arg("bypass_ratio"), py::arg("chart"),
             py::arg("runways"), py::arg("time_limit_s"), py::arg("reserve_s"),
             py::arg("start_utc_s"), py::arg("wind").none(true), py::arg("ground"))
        .def("now", [](const Single& s) { return kin_dict(s.now()); },
             "The state at the start of the next cycle: a dict with the frame.Kinematics field names.")
        .def("cycle", &Single::cycle, py::arg("words"), py::arg("sentence_s"))
        .def("set_wind", [](Single& s, std::shared_ptr<const WindGrid> wind) { s.set_wind(std::move(wind)); }, py::arg("wind").none(false),
             "The wind field from the next cycle on (Flight::set_wind).")
        .def_property_readonly("done", &Single::done)
        .def_property_readonly("count", &Single::count)
        .def_property_readonly("cycles", &Single::cycles)
        .def("flown", [](const Single& s) { return flown_dict(s.flown()); },
             "The record as a batch of one: a dict with the executor.Flown field names.");

    // ---- Batch: many flights on one clock
    py::class_<Batch>(m, "Batch", "Many flights on one clock (executor.Executor).")
        .def(py::init([](const std::vector<Config>& configs, const Array<double>& initial_state,
                         const Array<double>& aero_params, const Array<double>& frame_params,
                         const Array<double>& max_thrust_n,
                         const Array<double>& bypass_ratio, const Array<double>& charts, const Array<double>& runways,
                         const Array<double>& time_limit_s, const Array<std::int64_t>& start_cycle, const Array<double>& start_utc_s,
                         const std::vector<std::shared_ptr<const WindGrid>>& winds,
                         const std::vector<std::shared_ptr<const Ground>>& grounds, double reserve_s, int threads) {
                 require_threads(threads);
                 return Batch(configs, setups(initial_state, aero_params, frame_params, max_thrust_n, bypass_ratio,
                                              charts, runways, time_limit_s, start_cycle,
                                              start_utc_s, winds, grounds),
                              reserve_s, threads);
             }),
             py::arg("configs"), py::kw_only(), py::arg("initial_state"), py::arg("aero_params"),
             py::arg("frame_params"), py::arg("max_thrust_n"), py::arg("bypass_ratio"), py::arg("charts"),
             py::arg("runways"), py::arg("time_limit_s"), py::arg("start_cycle"),
             py::arg("start_utc_s"), py::arg("winds"), py::arg("grounds"), py::arg("reserve_s"),
             py::arg("threads") = 1)
        .def("__len__", &Batch::size)
        .def_property_readonly("count", &Batch::count)
        .def_property_readonly("cycles", &Batch::cycles)
        .def("now", [](const Batch& b) { return kins_dict(b.now()); },
             "Each flight's state now: a dict with the frame.Kinematics field names, [B] each.")
        .def("states", [](const Batch& b) { return states_array(b.states(), {b.size()}); },
             "[B, 7] each flight's geodetic row now.")
        .def("own_cycle", [](const Batch& b) { return to_array<std::int64_t>(b.own_cycle(), {b.size()}); })
        .def("done", [](const Batch& b) { return to_array<bool>(b.done(), {b.size()}); })
        .def("halted", [](const Batch& b) { return to_array<bool>(b.halted(), {b.size()}); })
        .def("done_cycle", [](const Batch& b) { return to_array<std::int64_t>(b.done_cycle(), {b.size()}); },
             "[B] the own cycle each flight was done at (never: cycles - 1 - start).")
        .def("time_limit_s", [](const Batch& b) { return to_array<double>(b.time_limit_s(), {b.size()}); })
        .def("cycle",
             [](Batch& b, const WordsBatch& words, const Array<double>& sentence_s) {
                 require_shape(sentence_s, {b.size()}, "sentence_s");
                 if (static_cast<std::int64_t>(words.rows.size()) != b.size())
                     throw std::invalid_argument("words must have one row per flight");
                 std::vector<double> times(sentence_s.data(), sentence_s.data() + b.size());
                 py::gil_scoped_release release;
                 b.cycle(words.rows, times);
             },
             py::arg("words"), py::arg("sentence_s"))
        .def("fly_cycles",
             [](Batch& b, const WordsBatch& words, std::int64_t count) {
                 if (static_cast<std::int64_t>(words.rows.size()) != b.size())
                     throw std::invalid_argument("words must have one row per flight");
                 if (count < 0) throw std::invalid_argument("count must be 0 or more, got " + std::to_string(count));
                 std::vector<State> rows;
                 {
                     py::gil_scoped_release release;
                     rows = b.fly_cycles(words.rows, count);
                 }
                 // [count][B] -> [B, count, 7]
                 return states_array(rows, {count, b.size()}).attr("transpose")(1, 0, 2).attr("copy")();
             },
             py::arg("words"), py::arg("count"),
             "Fly `count` cycles under the same words; the geodetic rows at each cycle's end, [B, count, 7].")
        .def("halt",
             [](Batch& b, const Array<bool>& flights) {
                 require_shape(flights, {b.size()}, "flights");
                 b.halt(std::vector<std::uint8_t>(flights.data(), flights.data() + b.size()));
             },
             py::arg("flights"))
        .def("extend_time_limit",
             [](Batch& b, const Array<double>& seconds) {
                 require_shape(seconds, {b.size()}, "seconds");
                 b.extend_time_limit(std::vector<double>(seconds.data(), seconds.data() + b.size()));
             },
             py::arg("seconds"))
        .def("take",
             [](const Batch& b, const Array<std::int64_t>& flights) {
                 return b.take(flight_indices(flights, b.size(), "flights"));
             },
             py::arg("flights"))
        .def_static("together",
                    [](const std::vector<std::tuple<const Batch*, Array<std::int64_t>, std::int64_t>>& parts,
                       int threads) {
                        require_threads(threads);
                        if (parts.empty()) throw std::invalid_argument("together needs one or more parts");
                        std::vector<Part> out;
                        for (const auto& [batch, flights, shift] : parts)
                            out.push_back(Part{batch, flight_indices(flights, batch->size(), "a part's flights"),
                                               shift});
                        return Batch::together(out, threads);
                    },
                    py::arg("parts"), py::arg("threads") = 1,
                    "Flights of several batches as one: parts = [(batch, flights, shift), ...].")
        .def("flown", [](const Batch& b) { return flown_dict(b.flown()); },
             "The record: a dict with the executor.Flown field names.");

    // ---- detail: the core's parts one at a time, for the tests of the design's rules (`tests/test_executor_cpp.py`:
    // the dead-beat command, the exact inverse, each limit, the conservative stop). One flight, plain
    // floats; a struct comes back as an object with read-only fields. Nothing outside the tests calls these.
    py::module_ d = m.def_submodule("detail", "The core's parts one at a time, for tests.");
    py::class_<Kin>(d, "Kin", "What the laws read (types.hpp Kin).")
        .def(py::init([](double e_m, double n_m, double height_m, double speed_mps, double track_deg, double gamma_rad,
                         double ground_speed_mps, double mass_kg) {
                 // No wind: the heading is the track, the path angle over the ground the air's.
                 return Kin{e_m,       n_m,       height_m,         speed_mps, track_deg, gamma_rad,
                            ground_speed_mps, mass_kg, track_deg, gamma_rad, 0.0,      0.0};
             }),
             py::kw_only(), py::arg("e_m"), py::arg("n_m"), py::arg("height_m"), py::arg("speed_mps"),
             py::arg("track_deg"), py::arg("gamma_rad"), py::arg("ground_speed_mps"), py::arg("mass_kg"))
        .def_readonly("e_m", &Kin::e_m)
        .def_readonly("n_m", &Kin::n_m)
        .def_readonly("height_m", &Kin::height_m)
        .def_readonly("speed_mps", &Kin::speed_mps)
        .def_readonly("track_deg", &Kin::track_deg)
        .def_readonly("gamma_rad", &Kin::gamma_rad)
        .def_readonly("ground_speed_mps", &Kin::ground_speed_mps)
        .def_readonly("mass_kg", &Kin::mass_kg);
    py::class_<BankStep>(d, "BankStep")
        .def_readonly("command_rad", &BankStep::command_rad)
        .def_readonly("mean_rad", &BankStep::mean_rad)
        .def_readonly("bank_cap", &BankStep::bank_cap)
        .def_readonly("bank_rate", &BankStep::bank_rate);
    py::class_<LoadStep>(d, "LoadStep")
        .def_readonly("wanted", &LoadStep::wanted)
        .def_readonly("command", &LoadStep::command)
        .def_readonly("load_factor", &LoadStep::load_factor);
    d.def("read_state", [](const State& state, const std::array<double, 4>& chart) {
              return read_state(state, Chart{chart[0], chart[1], chart[2], chart[3]});
          },
          py::arg("state"), py::arg("chart"));
    d.def("isa_density", &isa_density, py::arg("altitude_m"));
    d.def("decays", &decays, py::arg("config"));
    d.def("steer", &steer, py::arg("wanted"), py::arg("now"), py::arg("decay"));
    d.def("load_ceiling", &load_ceiling, py::arg("kin"), py::arg("thrust_now"), py::arg("density"),
          py::arg("aero"), py::arg("max_thrust_n"), py::arg("cycle_s"));
    d.def("stop_bank_rad", &stop_bank_rad, py::arg("error_deg"), py::arg("bank_now"), py::arg("speed_mps"),
          py::arg("config"), py::arg("decay_bank"));
    d.def("word_rate", &word_rate, py::arg("error_deg"), py::arg("to_go_s"), py::arg("cycle_s"));
    // The lateral and speed laws as objects with their per-flight state, so a test can hear words one cycle after
    // another.
    py::class_<Lateral>(d, "Lateral")
        .def(py::init<const Config&>(), py::arg("config"))
        .def("rate", [](Lateral& law, const Kin& kin, const WordsNow& words, const Array<double>& runways,
                        double time_s) {
                 require_shape(runways, {-1, RUNWAY_FIELDS}, "runways");
                 const Lateral::Rate r = law.rate(kin, words, runway_rows(runways.data(), runways.shape(0)), time_s);
                 return py::make_tuple(r.track_rate_deg_s, r.error_deg);
             }, py::arg("kin"), py::arg("words"), py::arg("runways"), py::arg("time_s"))
        .def_property_readonly("word_deg", &Lateral::word_deg);
    py::class_<Speed>(d, "Speed")
        .def(py::init<const Config&>(), py::arg("config"))
        .def("rate", [](Speed& law, const Kin& kin, const WordsNow& words, double time_s, double load,
                        const Aero& aero) {
                 const Speed::Rate r = law.rate(kin, words, time_s, load, aero);
                 return py::make_tuple(r.accel_mps2, r.accel_wanted_mps2, r.stall_floor);
             }, py::arg("kin"), py::arg("words"), py::arg("time_s"), py::arg("load"), py::arg("aero"));
    d.def("bank_limit_rad", &bank_limit_rad, py::arg("gamma_rad"), py::arg("ceiling"), py::arg("bank_max_rad"));
    d.def("bank_cap_rad", &bank_cap_rad, py::arg("kin"), py::arg("ceiling"), py::arg("config"),
          py::arg("go_around_climb"));
    d.def("bank", &bank, py::arg("kin"), py::arg("track_rate_deg_s"), py::arg("error_deg"), py::arg("bank_now"),
          py::arg("limit_rad"), py::arg("config"), py::arg("decay_bank"));
    d.def("load", &load, py::arg("kin"), py::arg("gamma_rate_rad_s"), py::arg("bank_mean_rad"),
          py::arg("load_now"), py::arg("ceiling"), py::arg("decay_load"), py::arg("normal_accel_max_mps2"));
    d.def("thrust_fraction", &thrust_fraction, py::arg("kin"), py::arg("accel_mps2"), py::arg("load"),
          py::arg("density"), py::arg("aero"), py::arg("max_thrust_n"));
    d.def("thrust_range", [](double bypass_ratio, double speed_mps, double altitude_m) {
              const ThrustRange r = thrust_range(bypass_ratio, speed_mps, altitude_m);
              return py::make_tuple(r.lowest, r.highest);
          }, py::arg("bypass_ratio"), py::arg("speed_mps"), py::arg("altitude_m"));
    d.def("relative", [](const Kin& kin, double threshold_e_m, double threshold_n_m, double course_deg) {
              const Relative r = relative(kin, Runway{threshold_e_m, threshold_n_m, course_deg, 0.0, 0.0, 0.0});
              return py::make_tuple(r.before_m, r.right_m, r.off_course_deg);
          }, py::arg("kin"), py::arg("threshold_e_m"), py::arg("threshold_n_m"), py::arg("course_deg"));
    d.def("plant_step", [](const Aero& aero, const FrameParams& frame, double max_thrust_n, const Actuators& taus,
                           double thrust_up_s, const State& state, const Actuators& actuators,
                           const Actuators& command, double duration_s, const std::array<double, 2>& wind) {
              const Plant::Step s =
                  Plant(aero, frame, max_thrust_n, taus, thrust_up_s).step(state, actuators, command, duration_s, wind);
              return py::make_tuple(s.state, s.actuators);
          }, py::arg("aero"), py::arg("frame"), py::arg("max_thrust_n"), py::arg("time_constants_s"),
          py::arg("thrust_up_time_constant_s"), py::arg("state"), py::arg("actuators"), py::arg("command"),
          py::arg("duration_s"), py::arg("wind") = std::array<double, 2>{0.0, 0.0});
}
