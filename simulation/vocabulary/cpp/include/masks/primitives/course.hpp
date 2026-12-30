// Where an aircraft is on a final, and where its track goes: the geometry every mask of a final is composed of.
// The procedure masks (`masks/procedure/procedure.hpp`) build rules 1–9 from it; the separation mask
// (`masks/separation/separation.hpp`) reads the same course frame and cone for "established" and the approach clock.
// No rule is decided here: each function answers one geometric question about one final.
//
// A final is one row of numbers in the order of `FinalField` (`vocabulary.masks.procedure.final_values` builds it by
// `FINAL_FIELD_NAMES`, so the order is defined here only); `const double* final` points at its first number.
#pragma once

#include <optional>

namespace masks {

enum FinalField : int {
    THRESHOLD_E = 0,   // the threshold in the airport frame, m
    THRESHOLD_N,
    ALONG_E,           // the unit vector along the course (sin, cos of the course)
    ALONG_N,
    FAF_M,             // the FAF's distance before the threshold along the course, m
    COURSE_WIDTH_M,    // the LPV cone: its half width at the threshold, m ...
    GARP_M,            // ... and the distance of its apex (the GARP) beyond the threshold, m
    THRESHOLD_M,       // the threshold's height above E, m
    OCS_ORIGIN_M,      // the W OCS (FAA Order 8260.58D 3-4-4): where its rising slope begins before the threshold, m ...
    OCS_ANGLE,         // ... its angle above the horizontal there, rad ...
    EARTH_R_M,         // ... the order's earth radius r, m ...
    EARTH_R_LTP_M,     // ... and r plus the threshold's elevation (MSL), m
    DECISION_M,        // the DA above E, m
    DA_POINT_M,        // the DA point: where the published glidepath is at the DA, its distance before the threshold, m
    ENTRY_M,           // the entry height: the published glidepath at the FAF, above E, m (rule 11's floor)
    MISSED_M,          // the published missed approach altitude above E, m (rule 13)
    FINAL_FIELD_COUNT
};
extern const char* const FINAL_FIELD_NAMES[FINAL_FIELD_COUNT];


// A point in a final's axes (`traffic_scene.final.relative_to_threshold`, the same operations in the same order, so a
// comparison falls on the same side as the labeller's reading of the runway frame): its distance before the threshold
// along the course (negative past it) and its distance right of the extended centreline looking along the course. The
// masks' one computation of it.
struct CourseFrame {
    double before_m;
    double right_m;
};
CourseFrame course_frame(const double* final, double e_m, double n_m);

// The LPV cone's half width at `before_m` before the threshold: growing linearly from its apex (the GARP) beyond the
// threshold (`final_approach.fas_geometry.course_halfwidth_m`).
double cone_half_width_m(const double* final, double before_m);

// A heading word's direction `relative_deg` clockwise from the course: (along, across) = (cos a, sin a) in the course's
// axes (along the course, to its right), and (e, n), the course's (sin, cos) turned clockwise by a by the angle-sum
// formulas. The masks' one conversion of a relative heading.
struct Direction {
    double along, across;  // in the course's axes
    double e, n;           // in the airport frame
};
Direction relative_direction(const double* final, double relative_deg);

// Where an aircraft is on one final: inside the FAF and the LPV cone, and its distance before the threshold.
struct OnFinal {
    bool inside;
    double before_threshold_m;
};
OnFinal on_final(const double* final, double e_m, double n_m);

// The W OCS's height above E abeam a point `before_threshold_m` before the threshold (8260.58D Formula 3-4-6).
double ocs_m(const double* final, double before_threshold_m);

// The OCS floor at a point: the height above E of the final's W OCS abeam it (8260.58D Formula 3-4-6), NaN outside the
// region.
double floor_m(const double* final, double e_m, double n_m);

// Rule 4's test of one heading word: from (e, n), along the track `relative_deg` from the final's course, `run_m`
// straight ahead, the end inside the region.
bool stays_inside(const double* final, double relative_deg, double e_m, double n_m, double run_m);

// Where a heading word's track meets the final approach course (rules 8 and 9): from the aircraft's place, the word's track `relative_deg` from
// the course. The straight line of the track meets the final approach course (the extended centreline, before the
// threshold) at the point `meet_m` before the threshold, `run_m` along the track from the aircraft. Only a track that
// does not turn its back on the threshold (|relative| ≤ 90°: towards it, or square across the course) intercepts it;
// a track away from the threshold (crossing the final outbound, 7110.65BB 5-9-3 "VECTORS ACROSS FINAL APPROACH
// COURSE"), one along the course, or one that never comes closer to it meets nothing (an empty answer).
struct Meeting {
    double meet_m;  // the distance of the meeting point before the threshold, m
    double run_m;   // the distance flown along the track to it, m
};
std::optional<Meeting> meets_course(const double* final, double relative_deg, double e_m, double n_m);

// The interception angle test of rules 8 and 9 (7110.65BB 5-9-2 a, TBL 5-9-1): a heading word whose straight line
// reaches the final approach course within `run_m` (the run of T) at more than `max_deg` from the course.
bool steep_interception(const std::optional<Meeting>& meeting, double relative_deg, double run_m, double max_deg);

}  // namespace masks
