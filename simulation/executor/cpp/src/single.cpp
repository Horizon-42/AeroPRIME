#include "autopilot/single.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>

#include "autopilot/numeric.hpp"

namespace autopilot {

Single::Single(const Config& config, FlightSetup setup, double reserve_s)
    : flight_(config, [&setup]() {
          // An "immediately invoked lambda": check the argument before the member is built from it.
          if (setup.start_cycle != 0) throw std::invalid_argument("a single flight starts at cycle 0");
          return std::move(setup);
      }(), reserve_s) {}

Flown Single::flown() const {
    const std::int64_t rows = flight_.count();
    Flown out = empty_flown(1, rows, flight_.config().cycle_s);
    write_flight(out, 0, flight_, rows, flight_.done() ? flight_.done_cycle() : cycles() - 1);
    return out;
}

Flown empty_flown(std::int64_t flights, std::int64_t rows, double cycle_s) {
    Flown out;
    out.flights = flights;
    out.rows = rows;
    const auto b = static_cast<std::size_t>(flights), t = static_cast<std::size_t>(rows);
    out.states.resize(b * (t + 1) * STATE_SIZE);
    out.commands.resize(b * t * 3);
    out.actuators.resize(b * (t + 1) * 3);
    out.wanted.resize(b * t * 3);
    out.limits.resize(LIMIT_COUNT * b * t);
    out.modes.resize(MODE_COUNT * b * t);
    out.runway.resize(b * t);
    out.done_cycle.resize(b);
    out.sentence_s.resize(b * t);
    out.cycle_s = cycle_s;
    return out;
}

void write_flight(Flown& out, std::int64_t b, const Flight& flight, std::int64_t own, std::int64_t done_cycle) {
    const Record& r = flight.record();
    const auto t = static_cast<std::size_t>(out.rows), i = static_cast<std::size_t>(b);
    const auto flights = static_cast<std::size_t>(out.flights);
    const auto n = static_cast<std::size_t>(own);   // the flight's own per-cycle rows
    // Boundaries: own row k for k <= n, then the last one again.
    for (std::size_t k = 0; k <= t; ++k) {
        const std::size_t from = std::min(k, n);
        std::memcpy(&out.states[(i * (t + 1) + k) * STATE_SIZE], r.states[from].data(), sizeof(State));
        const Actuators& a = from < r.actuators.size() ? r.actuators[from] : flight.actuators();
        std::memcpy(&out.actuators[(i * (t + 1) + k) * 3], a.data(), sizeof(Actuators));
    }
    // Per-cycle rows: own row k for k < n, then the last one again.
    for (std::size_t k = 0; k < t; ++k) {
        const std::size_t at = i * t + k;
        if (n == 0) {
            for (int c = 0; c < 3; ++c) {
                out.commands[at * 3 + c] = 0.0;
                out.wanted[at * 3 + c] = NaN;
            }
            out.runway[at] = 0;
            out.sentence_s[at] = 0.0;
            continue;  // the flags stay 0 (empty_flown)
        }
        const std::size_t from = std::min(k, n - 1);
        std::memcpy(&out.commands[at * 3], r.commands[from].data(), sizeof(Actuators));
        std::memcpy(&out.wanted[at * 3], r.wanted[from].data(), sizeof(Wanted));
        for (std::size_t f = 0; f < LIMIT_COUNT; ++f) out.limits[(f * flights + i) * t + k] = r.limits[from][f];
        for (std::size_t f = 0; f < MODE_COUNT; ++f) out.modes[(f * flights + i) * t + k] = r.modes[from][f];
        out.runway[at] = r.runway[from];
        out.sentence_s[at] = r.sentence_s[from];
    }
    out.done_cycle[i] = done_cycle;
}

}  // namespace autopilot
