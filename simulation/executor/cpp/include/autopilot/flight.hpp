// One flight of the executor: the core that both interfaces use (`Single` flies one, `Batch` flies many).
//
// A Flight is everything the executor holds of one aircraft: its setup, its laws' state, its actuators, and its own
// record from its own cycle 0. Because a flight's cycle reads nothing of any
// other flight (D97 (3)), a batch is just a list of Flights on one clock, and a copy of a flight (`Batch::take`) is a
// plain C++ copy of the object: every member, the record included, is copied by value.
//
// ONE CYCLE (vocabulary §5; `executor.Executor.cycle`), each step reading the one before it:
//   1. the lateral law gives the track rate; the inverse gives the bank command (its limit, the stopping bank, p);
//   2. the vertical law gives the path-angle rate at the cycle's mean bank; the inverse gives the load factor;
//   3. the speed law gives the airspeed rate at that load factor;
//   4. the inverse gives the thrust for it;
//   5. the plant integrates the cycle; the laws of the next cycle read the actuators it reached (D293).
// Then the judge's tests (`ends.hpp`) say whether the flight ended in this cycle.
#pragma once

#include "autopilot/laws.hpp"
#include "autopilot/plant.hpp"
#include "autopilot/types.hpp"

namespace autopilot {

// Refuse a runway word that is not a row of the flight's table (std::invalid_argument). `std::vector::operator[]` does
// not check its index: an index past the end reads memory that belongs to something else, so the check comes first.
void require_runway(const WordsNow& words, const FlightSetup& setup);

class Flight {
public:
    // `reserve_s`: the time the flight's go-arounds may add to its limit (GO_AROUND_EXTRA_S each).
    Flight(const Config& config, FlightSetup setup, double reserve_s);

    // The state at the start of the next cycle, as the laws read it (in the wind there and then, under air_frame).
    Kin now() const;
    // The wind (east, north) at the start of the next cycle: the field's at the flight's UTC time and height; zero
    // with no wind. Throws std::domain_error where the field knows none.
    std::array<double, 2> wind_now() const;
    // The wind field from the next cycle on (an air-referenced flight's; not null). The state is kept: the ground velocity
    // goes on and the airspeed steps by the change of the wind.
    void set_wind(std::shared_ptr<const WindGrid> wind);
    const State& state() const { return state_; }

    // Fly one own cycle under `words`, at sentence time `sentence_s` (recorded only: the laws' clock is the flight's
    // own time, count() * cycle_s; every caller gives the two equal). A done flight flies on, as in the torch batch:
    // its rows after `done_cycle` are recorded and not read by the judge.
    // Throws std::invalid_argument when a law refuses the words, or when a go-around extends the limit past the reserve.
    void cycle(const WordsNow& words, double sentence_s);

    // One own cycle held (a halted flight, `Executor.halt`). The torch batch runs the laws on every flight and then
    // puts a held flight's state back; `hold` does the same on copies: the laws' rates are recorded in `wanted` (and a
    // law refuses words as it would in `cycle`), and nothing else of this cycle is kept. The state, the actuators,
    // and every law's state stay; the command row repeats the last command; no limit and no mode is set;
    // the flight does not become done.
    void hold(const WordsNow& words, double sentence_s);

    // Hold the flight from the next cycle on. It cannot be undone.
    void halt() { halted_ = true; }

    // Give the flight `seconds` more time. Throws std::invalid_argument past the reserve, or for a done flight with
    // seconds != 0. `check_extension` only checks (a batch checks every flight before it extends any).
    void check_extension(double seconds) const;
    void extend_time_limit(double seconds);

    // Move the start cycle by `shift` cycles (`Batch::together`: the part's clock moved).
    void shift_start(std::int64_t shift) { start_cycle_ += shift; }

    bool done() const { return done_; }
    bool halted() const { return halted_; }
    // The own cycle at whose end the flight was done; -1 while it is not done. The interface decides what "never"
    // reads as (a single flight: its last cycle; a batch: the batch's last cycle minus the start).
    std::int64_t done_cycle() const { return done_cycle_; }
    std::int64_t start_cycle() const { return start_cycle_; }
    // Own cycles flown or held so far.
    std::int64_t count() const { return count_; }
    // The own cycles the flight is laid out for: ceil((time limit + reserve) / cycle), from the limit at the start.
    std::int64_t own_cycles() const;
    double time_limit_s() const { return time_limit_s_; }
    const Actuators& actuators() const { return actuators_; }
    const Config& config() const { return config_; }
    const FlightSetup& setup() const { return setup_; }
    std::int64_t runway_issued() const { return runway_issued_; }
    const Record& record() const { return record_; }

private:
    // Steps 1-4 of a cycle under `words`: the commands, what the laws asked, and the limits that bound. The laws and
    // the actuators are passed in, so `cycle` runs them on the flight's own and `hold` on copies.
    struct Plan {
        Actuators command;
        Wanted wanted;
        Limits limits;            // all but "stall", which is read after the plant
    };
    Plan plan(const Kin& now, const WordsNow& words, double time_s, Lateral& lateral, Vertical& vertical, Speed& speed,
              Actuators& actuators) const;

    Config config_;
    FlightSetup setup_;
    Plant plant_;
    Lateral lateral_;
    Vertical vertical_;
    Speed speed_;
    Actuators decay_;
    double decay_thrust_up_;              // exp(-cycle / the thrust's rising lag)

    double time_limit_s_;
    double most_s_;                       // time limit + reserve at the start
    std::int64_t start_cycle_;

    State state_;
    Actuators actuators_;                 // the plant's (the aircraft's), which the laws read; thrust NaN before the first cycle
    Actuators last_command_ = {0.0, 0.0, 0.0};
    std::int64_t runway_issued_ = -1;     // the step of the runway column's last word heard
    std::array<double, 2> last_wind_ = {0.0, 0.0};  // the wind of the last cycle flown (`wind_now`)
    bool done_ = false;
    bool halted_ = false;
    std::int64_t done_cycle_ = -1;
    std::int64_t count_ = 0;
    Record record_;
};

}  // namespace autopilot
