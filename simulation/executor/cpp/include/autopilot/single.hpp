// The single interface: one flight, one cycle at a time (the live executor of the frontend's Training view, the
// executor check's "single" way to fly).
#pragma once

#include "autopilot/flight.hpp"

namespace autopilot {

class Single {
public:
    // `setup.start_cycle` must be 0. `reserve_s`: the time the flight's go-arounds may add.
    Single(const Config& config, FlightSetup setup, double reserve_s);

    Kin now() const { return flight_.now(); }
    // Fly one cycle. The caller stops when `done()` is true.
    void cycle(const WordsNow& words, double sentence_s) { flight_.cycle(words, sentence_s); }

    // The wind field from the next cycle on (`Flight::set_wind`).
    void set_wind(std::shared_ptr<const WindGrid> wind) { flight_.set_wind(std::move(wind)); }

    bool done() const { return flight_.done(); }
    std::int64_t count() const { return flight_.count(); }
    // ceil((time limit + reserve) / cycle): the most cycles the flight can fly.
    std::int64_t cycles() const { return flight_.own_cycles(); }

    // The record as a batch of one. A flight never done has done_cycle = cycles() - 1.
    Flown flown() const;

private:
    Flight flight_;
};

// One flight's record written into a `Flown` at row `b` of `flights` rows (shared by Single and Batch):
// `rows` per-cycle rows; `own` the flight's own rows (from its own cycle 0), `own` <= `rows`; a row past the
// flight's own repeats its last own row (states and actuators: its last boundary). `done_cycle`: as the interface reads
// it. A flight with no own row (not started) gets its start state, its actuators now, zero commands, NaN wanted,
// no flag, runway 0 and sentence time 0: no reader reads such a row.
void write_flight(Flown& out, std::int64_t b, const Flight& flight, std::int64_t own, std::int64_t done_cycle);

// An empty `Flown` of `flights` x `rows`, every vector at its full size.
Flown empty_flown(std::int64_t flights, std::int64_t rows, double cycle_s);

}  // namespace autopilot
