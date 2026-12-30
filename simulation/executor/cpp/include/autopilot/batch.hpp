// The batch interface: many flights on one clock (the closed loop's executor, `executor.Executor`).
//
// The flights do not depend on each other (D97 (3)), so a batch is a vector of Flights and a clock. Each batch cycle,
// a flight before its start cycle WAITS (it takes no part and records nothing), a halted flight is HELD
// (`Flight::hold`), and every other flight FLIES (`Flight::cycle`). Because each flight records its own rows from its
// own cycle 0, `take` is a copy of some Flights and `together` only moves start cycles: no record is re-indexed.
//
// THREADS. With `threads` > 1 the flights are split into that many contiguous slices, one worker thread each. The
// slices write disjoint flights, so no lock is needed. With `threads` = 1 everything runs in the calling thread: the
// right choice when the caller already runs one process per core (the closed loop's speaking workers).
#pragma once

#include <vector>

#include "autopilot/flight.hpp"

namespace autopilot {

class Batch;

// One part of `Batch::together`: flights of one batch (repeats permitted) and the cycles its clock moves later by.
struct Part {
    const Batch* batch;  // a pointer that does not own: the caller keeps the batch alive during the call
    std::vector<std::int64_t> flights;
    std::int64_t shift;
};

class Batch {
public:
    // One Config and one FlightSetup per flight (a flight's own parameters: `executor.variation`). `reserve_s`: the
    // time each flight's go-arounds may add. Throws std::invalid_argument for a negative start cycle, a count of
    // configs other than the flights', or flights of other cycle periods (a batch runs on one clock).
    Batch(const std::vector<Config>& configs, std::vector<FlightSetup> setups, double reserve_s, int threads);

    std::int64_t size() const { return static_cast<std::int64_t>(flights_.size()); }
    // Batch cycles flown.
    std::int64_t count() const { return count_; }
    // Batch cycles laid out: the max over the flights of start + own cycles. `take` keeps the layout of the batch it
    // copies from; the constructor and `together` lay the cycles out for their own flights.
    std::int64_t cycles() const { return cycles_; }

    std::vector<Kin> now() const;                   // [B] each flight's state now, in its airport frame
    std::vector<State> states() const;              // [B] each flight's geodetic row now
    std::vector<std::int64_t> own_cycle() const;    // [B] count - start (negative: not started)
    std::vector<std::uint8_t> done() const;         // [B] 0/1
    std::vector<std::uint8_t> halted() const;       // [B] 0/1
    std::vector<std::int64_t> done_cycle() const;   // [B] as `flown` reads it (never done: cycles - 1 - start)
    std::vector<double> time_limit_s() const;       // [B] each flight's limit now (go-arounds included)

    // Fly one batch cycle. `words` and `sentence_s`: one per flight; a waiting flight's are not read.
    // Throws std::invalid_argument, before any flight changes, when a flight's runway word is not its table's or a go-around
    // would extend a limit past the reserve.
    void cycle(const std::vector<WordsNow>& words, const std::vector<double>& sentence_s);

    // Fly `count` batch cycles under the same words (one Δ row's words over its cycles). Each flight's sentence time
    // is max(own cycle, 0) * cycle_s. Returns the geodetic rows at the end of each cycle, [count][B] row-major.
    std::vector<State> fly_cycles(const std::vector<WordsNow>& words, std::int64_t count);

    // Hold the flights marked 1 from the next cycle on. [B].
    void halt(const std::vector<std::uint8_t>& flights);
    // Give each flight more time. [B], 0 for most. Checks every flight before it extends any: a refusal changes nothing.
    void extend_time_limit(const std::vector<double>& seconds);

    // A copy of the flights `flights` (repeats permitted) on the same clock and with the same layout.
    Batch take(const std::vector<std::int64_t>& flights) const;
    // Flights of several batches as one batch. Throws std::invalid_argument when the parts' moved clocks
    // (count + shift) differ, or when a shift moves a flight's start below 0.
    static Batch together(const std::vector<Part>& parts, int threads);

    // The record as `executor.Flown`: each flight's rows from its own cycle 0, its last row repeated to the batch's
    // length. A flight not started yet has no row of its own (`write_flight`).
    Flown flown() const;

private:
    Batch(double cycle_s, std::vector<Flight> flights, std::int64_t count, std::int64_t cycles, int threads);
    std::int64_t lay_out() const;
    // Refuse, before anything changes, what a law or the go-around time would refuse in the next `cycles` cycles
    // under `words` (the same words for each of them).
    void check_words(const std::vector<WordsNow>& words, std::int64_t cycles) const;
    // Call `work(first, last)` on contiguous slices of the flights, on up to `threads_` threads.
    template <typename Work>
    void for_slices(Work work);

    double cycle_s_;  // every flight's cycle period: the batch's clock
    std::vector<Flight> flights_;
    std::int64_t count_ = 0;
    std::int64_t cycles_ = 0;
    int threads_;
};

}  // namespace autopilot
