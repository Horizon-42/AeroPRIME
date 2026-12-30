#include "autopilot/flight.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "autopilot/ends.hpp"
#include "autopilot/frame.hpp"
#include "autopilot/inverse.hpp"
#include "autopilot/numeric.hpp"

namespace autopilot {

// `FlightSetup setup` is taken BY VALUE and then moved into the member: a caller that hands a temporary pays no copy
// (std::move turns the parameter into an "rvalue", so the member steals its vector of runways instead of copying it).
Flight::Flight(const Config& config, FlightSetup setup, double reserve_s)
    : config_(config),
      setup_(std::move(setup)),
      plant_(setup_.aero, setup_.frame, setup_.max_thrust_n, config.time_constants_s, config.thrust_up_time_constant_s),
      lateral_(config),
      vertical_(config),
      speed_(config),
      decay_(decays(config)),
      decay_thrust_up_(std::exp(-config.cycle_s / config.thrust_up_time_constant_s)),
      time_limit_s_(setup_.time_limit_s),
      most_s_(setup_.time_limit_s + reserve_s),
      start_cycle_(setup_.start_cycle),
      state_(setup_.initial_state),
      // The actuators start at bank 0 and load factor 1; the thrust is the first cycle's (NaN until then).
      actuators_{NaN, 0.0, 1.0} {
    if (setup_.runways.empty()) throw std::invalid_argument("a flight needs one or more candidate runways, got none");
    if (!setup_.ground) throw std::invalid_argument("a flight needs its airport's ground (terrain contact), got none");
    if (config_.air_frame != static_cast<bool>(setup_.wind))
        throw std::invalid_argument(config_.air_frame ? "an air-referenced flight needs its airport's wind field"
                                                      : "a flight with no wind was given a wind field");
    record_.states.push_back(state_);
}

std::array<double, 2> Flight::wind_now() const {
    if (!config_.air_frame) return {0.0, 0.0};
    // A done flight flies on until the batch is done (it may sink below the field, or its state be NaN after a
    // dynamics failure): it keeps the wind of its last cycle, and the field is read only while it flies.
    if (done_ || !all_finite(state_)) return last_wind_;
    return setup_.wind->at(setup_.start_utc_s + static_cast<double>(count_) * config_.cycle_s, state_[STATE_ALT]);
}

void Flight::set_wind(std::shared_ptr<const WindGrid> wind) {
    if (!config_.air_frame || !wind) throw std::invalid_argument("only an air-referenced flight takes a wind field, and it needs one");
    setup_.wind = std::move(wind);
}

Kin Flight::now() const {
    if (!config_.air_frame) return read_state(state_, setup_.chart);
    const std::array<double, 2> wind = wind_now();
    return read_state_in_wind(state_, setup_.chart, wind[0], wind[1]);
}

std::int64_t Flight::own_cycles() const { return static_cast<std::int64_t>(std::ceil(most_s_ / config_.cycle_s)); }

void Flight::check_extension(double seconds) const {
    if (time_limit_s_ + seconds > most_s_) throw std::invalid_argument("a time limit extended past the executor's reserve");
    if (seconds != 0.0 && done_) throw std::invalid_argument("a time limit extended for a flight already done");
}

void Flight::extend_time_limit(double seconds) {
    check_extension(seconds);
    time_limit_s_ = time_limit_s_ + seconds;
}

// A go-around's climb, where its bank limit holds (`vertical.py`, THE GO-AROUND): G true and the aircraft below the
// missed approach altitude M of the runway in force, where the climb ends (the user, 2026-12-06).
static bool go_around_climb(const WordsNow& words, const Kin& now, const std::vector<Runway>& runways) {
    return words.go_around && now.height_m < runways[static_cast<std::size_t>(words.runway)].missed_altitude_m;
}

Flight::Plan Flight::plan(const Kin& now, const WordsNow& words, double time_s, Lateral& lateral, Vertical& vertical,
                          Speed& speed, Actuators& actuators) const {
    const Aero& aero = setup_.aero;
    const double max_thrust = setup_.max_thrust_n;
    const double density = isa_density(now.height_m);
    const double ceiling = load_ceiling(now, actuators[THRUST], density, aero, max_thrust, config_.cycle_s);

    // 1. lateral: the track rate, then the bank through its lag
    const Lateral::Rate lateral_rate = lateral.rate(now, words, setup_.runways, time_s);
    const BankStep b = bank(now, lateral_rate.track_rate_deg_s, lateral_rate.error_deg, actuators[BANK],
                            bank_cap_rad(now, ceiling, config_, go_around_climb(words, now, setup_.runways)), config_,
                            decay_[BANK]);

    // 2. vertical: the path-angle rate at the cycle's mean bank, then the load factor through its lag
    const ThrustRange range = thrust_range(setup_.bypass_ratio, now.speed_mps, now.height_m);
    const Vertical::Rate vertical_rate =
        vertical.rate(now, words, setup_.chart.elevation_m, time_s, actuators[LOAD], b.mean_rad);
    const LoadStep l = load(now, vertical_rate.gamma_rate_rad_s, b.mean_rad, actuators[LOAD], ceiling, decay_[LOAD],
                            config_.normal_accel_max_mps2);

    // 3. speed at that load factor
    const Speed::Rate speed_rate = speed.rate(now, words, time_s, l.wanted, aero);

    // 4. the thrust for it, through its lag. The first cycle's thrust is in effect at once: the plant starts at it,
    //    so an aircraft is not flown from an engine at an unknown setting.
    const double solved = thrust_fraction(now, speed_rate.accel_mps2, l.wanted, density, aero, max_thrust);
    const double thrust = tclamp(solved, range.lowest, range.highest);
    if (std::isnan(actuators[THRUST])) actuators[THRUST] = thrust;
    // The thrust rises through its rising lag (the plant's, `Plant::rhs`).
    const double steered =
        steer(thrust, actuators[THRUST], thrust > actuators[THRUST] ? decay_thrust_up_ : decay_[THRUST]);
    const double thrust_command = tclamp(steered, range.lowest, range.highest);

    Plan out;
    out.command = {thrust_command, b.command_rad, l.command};
    out.wanted = {lateral_rate.track_rate_deg_s, vertical_rate.gamma_rate_rad_s, speed_rate.accel_wanted_mps2};
    // The flags in the order of LIMIT_NAMES: bank_cap, bank_rate, load_factor, stall_floor, thrust_max, thrust_min,
    // stall (set by the caller after the plant).
    out.limits = {b.bank_cap,
                  b.bank_rate,
                  l.load_factor,
                  speed_rate.stall_floor,
                  solved > range.highest || steered > range.highest,
                  solved < range.lowest || steered < range.lowest,
                  false};
    return out;
}

void require_runway(const WordsNow& words, const FlightSetup& setup) {
    if (words.runway < 0 || words.runway >= static_cast<std::int64_t>(setup.runways.size()))
        throw std::invalid_argument("the runway word " + std::to_string(words.runway) + " is not one of the flight's " +
                                    std::to_string(setup.runways.size()) + " candidate runways");
}

void Flight::cycle(const WordsNow& words, double sentence_s) {
    require_runway(words, setup_);  // before anything changes
    const std::int64_t cycle = count_;
    const Kin now = this->now();
    const double dt = config_.cycle_s;

    // A go-around word heard now (a runway-column word written at a new step, while G) gives the flight more time —
    // at most the reserve left: the most go-arounds is the speaker's grammar mask, the executor flies every word it is
    // given (user 2026-11-20).
    const std::int64_t issued = words.issued_step[COLUMN_RUNWAY];
    if (words.go_around && issued != runway_issued_ && !done_) {
        time_limit_s_ = std::min(time_limit_s_ + GO_AROUND_EXTRA_S, most_s_);  // not done: checked above
    }
    runway_issued_ = issued;

    const double time_s = static_cast<double>(cycle) * dt;
    Plan p = plan(now, words, time_s, lateral_, vertical_, speed_, actuators_);

    // 5. the plant
    const Actuators start_actuators = actuators_;
    // The wind of this cycle: the plant holds it, and the state after the cycle is read in it.
    const std::array<double, 2> wind = {now.wind_east_mps, now.wind_north_mps};
    last_wind_ = wind;
    const Plant::Step step = plant_.step(state_, actuators_, p.command, dt, wind);
    state_ = step.state;
    actuators_ = step.actuators;
    const Kin after = config_.air_frame ? read_state_in_wind(state_, setup_.chart, wind[0], wind[1])
                                        : read_state(state_, setup_.chart);
    // "stall": the wing cannot give the load factor the actuator reached (the dynamics' stall cut-off).
    const bool stalled = polar(actuators_[LOAD], after.speed_mps, after.mass_kg, isa_density(after.height_m),
                               setup_.aero).stalled;
    p.limits[LIMIT_COUNT - 1] = stalled;
    last_command_ = p.command;

    record_.actuators.push_back(start_actuators);
    record_.states.push_back(state_);
    record_.commands.push_back(p.command);
    record_.wanted.push_back(p.wanted);
    record_.runway.push_back(words.runway);
    record_.sentence_s.push_back(sentence_s);
    record_.limits.push_back(p.limits);
    record_.modes.push_back(Modes{words.go_around});

    // Where the judge ends the flight: a crossing of any candidate's threshold plane, interpolated between the two
    // rows, that is an approach crossing of R or a crossing of another candidate; ground contact (below R's threshold
    // elevation on any row but one that crosses R's plane; or below the terrain grid's ground away from every threshold,
    // `terrain_contact`);
    // a dynamics failure; or the time limit.
    bool crossed = false;
    const std::size_t candidates = setup_.runways.size();
    for (std::size_t index = 0; index < candidates; ++index) {
        const Runway& candidate = setup_.runways[index];
        const Relative was = relative(now, candidate);
        const Relative past = relative(after, candidate);
        if (!plane_crossed(was.before_m, past.before_m)) continue;  // also skips a NaN padding row
        const double fraction = tclamp(was.before_m / (was.before_m - past.before_m), 0.0, 1.0);
        const Crossing c = crossing_ends(was.right_m + fraction * (past.right_m - was.right_m), past.off_course_deg,
                                         words.go_around, static_cast<std::int64_t>(index) == words.runway, candidate,
                                         config_.lined_up_deg);
        crossed = crossed || c.approach || c.other;
    }
    const Runway& runway = setup_.runways[static_cast<std::size_t>(words.runway)];
    const double was = relative(now, runway).before_m, past = relative(after, runway).before_m;
    // the nearest candidate's threshold (a padding row's NaN never nearer)
    double nearest = std::numeric_limits<double>::infinity();
    for (const Runway& candidate : setup_.runways) {
        const double d = std::hypot(after.e_m - candidate.threshold_e_m, after.n_m - candidate.threshold_n_m);
        if (d < nearest) nearest = d;
    }
    const bool finished = crossed ||
                          ground_contact(was, past, after.height_m - runway.elevation_m) ||
                          terrain_contact(after.height_m, setup_.ground->grid.at(after.e_m, after.n_m), nearest) ||
                          dynamics_failure(all_finite(state_), after.speed_mps, stalled) ||
                          static_cast<double>(cycle + 1) * dt >= time_limit_s_;
    if (finished && !done_) done_cycle_ = cycle;
    done_ = done_ || finished;
    ++count_;
}

void Flight::hold(const WordsNow& words, double sentence_s) {
    require_runway(words, setup_);
    // The laws run on copies: `Lateral lateral = lateral_;` calls the copy constructor the compiler wrote for the
    // class, which copies every member. The originals are untouched when the copies go out of scope.
    Lateral lateral = lateral_;
    Vertical vertical = vertical_;
    Speed speed = speed_;
    Actuators actuators = actuators_;
    const Plan p = plan(now(), words, static_cast<double>(count_) * config_.cycle_s, lateral, vertical, speed,
                        actuators);

    record_.actuators.push_back(actuators_);
    record_.states.push_back(state_);
    record_.commands.push_back(last_command_);
    record_.wanted.push_back(p.wanted);
    record_.runway.push_back(words.runway);
    record_.sentence_s.push_back(sentence_s);
    record_.limits.push_back(Limits{});  // `Limits{}` value-initialises: every flag false
    record_.modes.push_back(Modes{});
    ++count_;
}

}  // namespace autopilot
