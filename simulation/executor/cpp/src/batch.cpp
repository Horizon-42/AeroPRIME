#include "autopilot/batch.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#include "autopilot/single.hpp"

namespace autopilot {

namespace {  // an unnamed namespace: these names are private to this file

// The words a flight refuses (a runway outside its table, `Flight::cycle`) and a law refuses (`Vertical::rate`,
// `Speed::rate`), checked without running the flight.
void check_flight_words(const Flight& flight, const FlightSetup& setup, const WordsNow& w, const Config& config) {
    (void)flight;  // `(void)x` marks a parameter as deliberately unused (no compiler warning)
    require_runway(w, setup);
    if (w.no_level_off && !(ANGLE_LEVEL + 1 <= w.angle_class && w.angle_class <= config.n_descent))
        throw std::invalid_argument("\"no level-off\" in force without a descent class (vocabulary §3.7, rule 4)");
    if (w.no_level_off && w.go_around)
        throw std::invalid_argument("\"no level-off\" in force while a go-around is (vocabulary §3.7, rules 5 and 6)");
    const auto& a = setup.approach_speeds;
    if (w.unspecified && !w.go_around && (std::isnan(a[0]) || std::isnan(a[1]) || std::isnan(a[2])))
        throw std::invalid_argument("\"unspecified\" in force for a flight whose type publishes no approach speed");
}

}  // namespace

Batch::Batch(const Config& config, std::vector<FlightSetup> setups, double reserve_s, int threads)
    : config_(config), threads_(threads) {
    flights_.reserve(setups.size());  // one allocation for all flights instead of several as the vector grows
    for (FlightSetup& setup : setups) {
        if (setup.start_cycle < 0) throw std::invalid_argument("a flight's start cycle is negative");
        flights_.emplace_back(config, std::move(setup), reserve_s);  // build the Flight in place, no temporary
    }
    cycles_ = lay_out();
}

Batch::Batch(const Config& config, std::vector<Flight> flights, std::int64_t count, std::int64_t cycles, int threads)
    : config_(config), flights_(std::move(flights)), count_(count), cycles_(cycles), threads_(threads) {}

std::int64_t Batch::lay_out() const {
    std::int64_t most = 0;
    for (const Flight& f : flights_) most = std::max(most, f.start_cycle() + f.own_cycles());
    return most;
}

std::vector<Kin> Batch::now() const {
    std::vector<Kin> out;
    out.reserve(flights_.size());
    for (const Flight& f : flights_) out.push_back(f.now());
    return out;
}

std::vector<State> Batch::states() const {
    std::vector<State> out;
    out.reserve(flights_.size());
    for (const Flight& f : flights_) out.push_back(f.state());
    return out;
}

std::vector<std::int64_t> Batch::own_cycle() const {
    std::vector<std::int64_t> out;
    out.reserve(flights_.size());
    for (const Flight& f : flights_) out.push_back(count_ - f.start_cycle());
    return out;
}

std::vector<std::uint8_t> Batch::done() const {
    std::vector<std::uint8_t> out;
    out.reserve(flights_.size());
    for (const Flight& f : flights_) out.push_back(f.done());
    return out;
}

std::vector<std::uint8_t> Batch::halted() const {
    std::vector<std::uint8_t> out;
    out.reserve(flights_.size());
    for (const Flight& f : flights_) out.push_back(f.halted());
    return out;
}

std::vector<std::int64_t> Batch::done_cycle() const {
    std::vector<std::int64_t> out;
    out.reserve(flights_.size());
    for (const Flight& f : flights_) out.push_back(f.done() ? f.done_cycle() : cycles_ - 1 - f.start_cycle());
    return out;
}

std::vector<double> Batch::time_limit_s() const {
    std::vector<double> out;
    out.reserve(flights_.size());
    for (const Flight& f : flights_) out.push_back(f.time_limit_s());
    return out;
}

std::vector<std::uint8_t> Batch::level_captured() const {
    std::vector<std::uint8_t> out;
    out.reserve(flights_.size());
    for (const Flight& f : flights_) out.push_back(f.level_captured());
    return out;
}

void Batch::check_words(const std::vector<WordsNow>& words, std::int64_t cycles) const {
    for (std::size_t i = 0; i < flights_.size(); ++i) {
        const Flight& f = flights_[i];
        if (count_ + cycles <= f.start_cycle()) continue;  // waiting through every cycle: its words are not read
        check_flight_words(f, f.setup(), words[i], config_);
        // The go-around a flying flight would hear now (`Flight::cycle`): within its reserve.
        if (!f.halted() && words[i].go_around && words[i].issued_step[COLUMN_RUNWAY] != f.runway_issued() &&
            !f.done())
            f.check_extension(GO_AROUND_EXTRA_S);
    }
}

template <typename Work>
void Batch::for_slices(Work work) {
    const std::size_t n = flights_.size();
    const std::size_t workers = std::min<std::size_t>(static_cast<std::size_t>(threads_), n);
    if (workers <= 1) {
        work(std::size_t{0}, n);
        return;
    }
    // An exception thrown inside a thread cannot cross into another thread by itself: each worker catches it into an
    // `std::exception_ptr`, and the calling thread rethrows the first one after every worker has joined.
    std::vector<std::thread> pool;
    std::vector<std::exception_ptr> errors(workers);
    for (std::size_t w = 0; w < workers; ++w) {
        const std::size_t first = n * w / workers, last = n * (w + 1) / workers;
        // The lambda captures `work`, the slice and its error slot by reference/value; it runs on the new thread.
        pool.emplace_back([&work, &errors, w, first, last]() {
            try {
                work(first, last);
            } catch (...) {
                errors[w] = std::current_exception();
            }
        });
    }
    for (std::thread& t : pool) t.join();  // wait for every worker: never leave a thread running past this scope
    for (const std::exception_ptr& e : errors)
        if (e) std::rethrow_exception(e);
}

void Batch::cycle(const std::vector<WordsNow>& words, const std::vector<double>& sentence_s) {
    check_words(words, 1);
    const std::int64_t now = count_;
    for_slices([&](std::size_t first, std::size_t last) {
        for (std::size_t i = first; i < last; ++i) {
            Flight& f = flights_[i];
            if (now < f.start_cycle()) continue;
            if (f.halted())
                f.hold(words[i], sentence_s[i]);
            else
                f.cycle(words[i], sentence_s[i]);
        }
    });
    ++count_;
}

std::vector<State> Batch::fly_cycles(const std::vector<WordsNow>& words, std::int64_t count) {
    const std::size_t b = flights_.size();
    std::vector<State> rows(static_cast<std::size_t>(count) * b);
    // The words are the same for every cycle of the call, so one check covers every flight that flies in it.
    check_words(words, count);
    const std::int64_t start = count_;
    for_slices([&](std::size_t first, std::size_t last) {
        for (std::size_t i = first; i < last; ++i) {
            Flight& f = flights_[i];
            for (std::int64_t k = 0; k < count; ++k) {
                const std::int64_t own = start + k - f.start_cycle();
                if (own >= 0) {
                    const double sentence = static_cast<double>(own) * config_.cycle_s;
                    if (f.halted())
                        f.hold(words[i], sentence);
                    else
                        f.cycle(words[i], sentence);
                }
                rows[static_cast<std::size_t>(k) * b + i] = f.state();
            }
        }
    });
    count_ += count;
    return rows;
}

void Batch::halt(const std::vector<std::uint8_t>& flights) {
    for (std::size_t i = 0; i < flights_.size(); ++i)
        if (flights[i]) flights_[i].halt();
}

void Batch::extend_time_limit(const std::vector<double>& seconds) {
    for (std::size_t i = 0; i < flights_.size(); ++i) flights_[i].check_extension(seconds[i]);
    for (std::size_t i = 0; i < flights_.size(); ++i) flights_[i].extend_time_limit(seconds[i]);
}

Batch Batch::take(const std::vector<std::int64_t>& flights) const {
    std::vector<Flight> copies;
    copies.reserve(flights.size());
    for (std::int64_t f : flights) copies.push_back(flights_[static_cast<std::size_t>(f)]);  // a copy of the Flight
    return Batch(config_, std::move(copies), count_, cycles_, threads_);
}

Batch Batch::together(const std::vector<Part>& parts, int threads) {
    const std::int64_t count = parts.front().batch->count_ + parts.front().shift;
    for (const Part& p : parts)
        if (p.batch->count_ + p.shift != count)
            throw std::invalid_argument("the parts' clocks, moved, are not at one cycle");
    std::vector<Flight> flights;
    for (const Part& p : parts)
        for (std::int64_t f : p.flights) {
            Flight copy = p.batch->flights_[static_cast<std::size_t>(f)];
            copy.shift_start(p.shift);
            if (copy.start_cycle() < 0) throw std::invalid_argument("a part's cycles left out are a flight's own");
            flights.push_back(std::move(copy));
        }
    Batch out(parts.front().batch->config_, std::move(flights), count, 0, threads);
    out.cycles_ = out.lay_out();
    return out;
}

Flown Batch::flown() const {
    Flown out = empty_flown(size(), count_, config_.cycle_s);
    const std::vector<std::int64_t> ends = done_cycle();
    for (std::size_t i = 0; i < flights_.size(); ++i) {
        const Flight& f = flights_[i];
        write_flight(out, static_cast<std::int64_t>(i), f, std::max<std::int64_t>(count_ - f.start_cycle(), 0), ends[i]);
    }
    return out;
}

}  // namespace autopilot
