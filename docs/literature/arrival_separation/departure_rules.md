# Departure separation in JO 7110.65BB: the tower's runway rules and the radar departure rules (read 2026-11-20)

Why: step S9 of `docs/data_pipe/traffic_windows/recorded_traffic_kinds.md`. Recorded departures enter the windows at the
level `departures`, and a pair with a departure is today judged by the radar rule (3 NM / 1,000 ft, `NO_RUNWAY`). The
user's decision (S6 read, 2026-11-20): such a pair is judged by JO 7110.65's departure rules (3-9, 3-10, 5-8), in the
one separation judge. This note holds the text those rules are written from.

How to read it (the README conventions):
- Every quote is copied from a page saved in `papers/` (HTML, fetched 2026-11-20; the HTML index reads "Effective:
  7/9/2026 Change: Change 3"). Subparagraph letters and numbers are taken from the consolidated PDF
  (`../runway_assignment/official/FAA_Order_JO_7110.65BB_Air_Traffic_Control_w_Chg1-3_2026-07-09.pdf`), because the
  HTML drops them. Quotes are kept under about 30 words; "…" marks a cut.
- SI values stand beside the original units: 1 ft = 0.3048 m; "miles" = NM (1-2-1: "'Miles' means nautical miles
  unless otherwise specified"), 1 NM = 1,852 m.
- "(reading)" marks a step the text does not state; "(arithmetic)" a number computed here. Nothing is from memory.
- Notices: none in force amends 3-9-6…3-9-9, 3-10-3/3-10-4, 5-5-1, 5-5-4 or 5-8. N JO 7110.803/.804/.805 change
  chapter 7 and 7-4-4 (README §1.1). **N JO 7110.807** (ASDE, effective 2026-10-18, new since the README) changes
  3-1-9, 3-9-4 (line up and wait), 3-10-5 (landing clearance) and 5-14-5, none of the paragraphs below
  (`papers/FAA_N_JO_7110.807_ASDE_eff2026-10-18.pdf`).

Categories: two schemes are used below. **SRS I/II/III** (same-runway separation, 3-9-6 a NOTE) and **CWT A–I** (wake,
README §2.3). Both are columns of the parsed 7360.1K CSV (`papers/FAA_JO_7360.1K_AppendixA_categories_parsed.csv`).
Our common types are SRS III: B738, A320, A321, A20N, B38M, B739 are CWT F; E75L, CRJ9, E145 are G; C560 is H; B752 is
E; B763 is C; B77W is B. SRS I or II are light props (C172, SR22, PC12, C208 are SRS I, CWT I; BE9L is SRS II). BE20 is
SRS III, CWT I.

What our data has, for every aircraft: 2 s positions and MSL heights, ground speed and track, the aircraft type (→ CWT
and SRS); for a departure, its runway end and lift-off time (S1); for an arrival, the runway in force (R). Runway
geometry (thresholds, ends, centerline spacing, intersections) is in the airport frame. **Not in the data**: tower
clearance times, the start of the take-off roll, an intersection departure (where the roll starts), the controller's
intent ("turning to avert any conflict"), visual separation, hold-short instructions (LAHSO), whether a SID is RNAV,
radar identification.

## 1 Definitions

| source | quote | note |
|---|---|---|
| P/CG AIRBORNE | "An aircraft is considered airborne when all parts of the aircraft are off the ground." | our lift-off time (S1) is the estimate of this instant |
| P/CG TAKEOFF ROLL | "The process whereby an aircraft is aligned with the runway centerline and the aircraft is moving with the intent to take off." | the roll start is **not** in our data |
| P/CG CLEAR OF THE RUNWAY | "…exiting or crossing a runway, to be clear of the runway when all parts of the aircraft are beyond the runway edge…" | needs ground rows after touchdown |
| P/CG LANDING ROLL | "The distance from the point of touchdown to the point where the aircraft can be brought to a stop or exit the runway." | |
| 1-2-2 | "SAME COURSES are courses whose protected airspaces are coincident, overlap, or intersect and whose angular difference is less than 45 degrees." | crossing 45–135° inclusive; opposite/reciprocal > 135–180° |
| 3-9-6 a NOTE | "CATEGORY I− small single-engine propeller driven aircraft weighing 12,500 lbs. or less, and all helicopters." "CATEGORY II− small twin-engine propeller driven aircraft weighing 12,500 lbs. or less." "CATEGORY III− all other aircraft." | SRS; 12,500 lb = 5,670 kg (arithmetic) |
| P/CG AIRCRAFT WAKE CATEGORIES | CWT A–I | quoted in README §2.3 |
| 5-8-3 NOTE 2 | "Consider known aircraft performance characteristics when applying initial separation to successive departing aircraft." | the only use of "initial separation" in these paragraphs; it is not defined |
| 5-8-3 NOTE 1 | "'Immediately after departure' is considered to be any turn that provides at least the minimum required divergence that commences no later than 2 miles from the DER." | 2 NM = 3,704 m from the departure end of the runway |
| 5-8-3 NOTE 1 | "…assumes a climb to 400 feet above the departure end of runway (DER) elevation before a turn is commenced." "…a climb gradient of 200 feet per nautical mile from the DER." | 400 ft = 121.9 m; 200 ft/NM = 3.29 % (arithmetic) |

## 2 Chapter 3 section 9: departure procedures and separation (the tower)

### 2.1 3-9-6 Same runway separation

| ¶ | quote | values (SI) | a judge needs | our data |
|---|---|---|---|---|
| 3-9-6 (lead) | "Separate a departing aircraft from a preceding departing or arriving aircraft using the same runway by ensuring that it does not begin takeoff roll until:" | the instant is the follower's **roll start** | follower's roll start | **no** (lift-off only; lift-off is later than roll start) |
| a | "The other aircraft has departed and crossed the runway end or turned to avert any conflict." | — | leader's position vs the runway end; leader's turn | position yes; "to avert any conflict" is intent, **no** |
| a (cont.) | "If you can determine distances by reference to suitable landmarks, the other aircraft needs only be airborne if the following minimum distance exists between aircraft:" | — | leader airborne; distance between the two | yes (leader's lift-off; positions). "Suitable landmarks" is a facility fact, **no** |
| a1 / a2 | "When only Category I aircraft are involved- 3,000 feet." / "When a Category I aircraft is preceded by a Category II aircraft- 3,000 feet." | 914.4 m | SRS of both | yes |
| a3 | "When either the succeeding or both are Category II aircraft- 4,500 feet." | 1,371.6 m | SRS | yes |
| a4 | "When either is a Category III aircraft- 6,000 feet." | 1,828.8 m; **every jet pair** | SRS | yes |
| a5 | "When the succeeding aircraft is a helicopter or powered‐lift aircraft, visual separation may be applied in lieu of using distance minima." | — | | |
| b | "A preceding landing aircraft is clear of the runway." | departure behind an arrival on the same runway | arrival's ground track beyond the runway edge | only if the arrival's record holds ground rows (not checked here) |
| e | "The minima in paragraph 5-5-4, Minima, subparagraph g and TBL 5-5-1, may be applied in lieu of the time interval requirements in subparagraphs f, g, and h." | TBL 5-5-1 (README §2.3) in NM: B/D leader → F/G follower 5 NM (9,260 m); C → F/G 3.5 NM (6,482 m); A → F/G 7 NM (12,964 m); E → I 4 NM (7,408 m) | distance at the follower's lift-off | **yes** |
| e (cont.) | "When paragraph 5-5-4, TBL 5-5-1, is applied, ensure that the appropriate radar separation exists at or prior to the time an aircraft becomes airborne." | the instant is the follower's **lift-off** | | **yes** |
| e NOTE 2 | "Takeoff clearance to the following aircraft should not be issued until the time interval has passed after the preceding aircraft begins takeoff roll." | intervals f–k run from the **leader's roll start** | leader's roll start | **no** |
| f | "Separate aircraft taking off from the same runway or a parallel runway separated by less than 2,500 feet (see FIG 3-9-4):" | 2,500 ft = 762 m | | |
| f1 | "Category B, C, D, E, F, G, H, or I aircraft behind Category A aircraft – 3 minutes." | 180 s | CWT | yes |
| f2 | "Category B, C, D, E, F, G, H, or I aircraft behind Category B or D aircraft – 2 minutes." | 120 s | CWT | yes |
| f3 | "Category E, F, G, H, or I aircraft behind Category C aircraft – 2 minutes." | 120 s | CWT | yes |
| g | "Separate a Category I aircraft behind a Category E aircraft by 2 minutes when departing:" (1) "The same runway or a parallel runway separated by less than 700 feet." (2) "A parallel runway separated by 700 feet or more if projected flight paths will cross." | 120 s; 700 ft = 213.4 m | CWT; whether paths cross | crossing: from tracks (reading) |
| h | "Separate aircraft departing from a parallel runway separated by 2,500 feet or more if projected flight paths will cross" | same intervals as f1–f3 (180 / 120 / 120 s) | | as f, plus crossing |
| i | "Separate aircraft when operating on a runway with a displaced landing threshold if projected flight paths will cross when either a departure follows an arrival or an arrival follows a departure…" | f1–f3 plus "Category I aircraft behind Category E aircraft – 2 minutes." | displaced threshold | runway data: whether a threshold is displaced was not checked |
| j | "Separate an aircraft behind another aircraft that has departed or made a low/missed approach when utilizing opposite direction takeoffs or landings on the same or parallel runways separated by less than 2,500 feet…" | A → B…I **4 min (240 s)**; B or D → B…I **3 min (180 s)**; C → E…I **3 min (180 s)** | direction (runway end) | yes |
| k | "Separate a Category I aircraft behind a Category E aircraft that has departed or made a low/missed approach by 3 minutes when utilizing opposite direction takeoffs or landings from:" (same runway or parallel < 700 ft; ≥ 700 ft if paths cross) | 180 s | | yes |
| l | "Do not approve pilot requests to deviate from the required intervals contained in subparagraphs f through k." | | | |
| m | "Separate a Category I aircraft behind a Category F or G aircraft that has departed or made a low/missed approach when utilizing opposite direction takeoffs on the same runway by 3 minutes unless a pilot has initiated a request to deviate…" | 180 s, waivable by the pilot | pilot request | **no** |

Not a minimum: 3-9-5 "Takeoff clearance need not be withheld until prescribed separation exists if there is a
reasonable assurance it will exist when the aircraft starts takeoff roll." (Reading) The instant that counts is the
roll start, not the clearance.

### 2.2 3-9-7 Wake turbulence separation for intersection departures

| ¶ | quote | values (SI) | our data |
|---|---|---|---|
| a1 | "Separate a Category I aircraft taking off from an intersection on the same runway (same or opposite direction takeoff) behind a departing Category F, G, or H aircraft…" "…at least 3 minutes after the preceding aircraft has taken off." | 180 s, from the leader's **take-off** (not roll start) | where the roll starts: **no** |
| a2 | Category I behind Category E from an intersection: 3 minutes, same runway or parallel < 700 ft; parallel ≥ 700 ft (or thresholds offset ≥ 500 ft) "if projected flight paths will cross" | 180 s; 700 ft = 213.4 m; 500 ft = 152.4 m | **no** |
| a3 | "Separate aircraft departing from an intersection on the same runway (same or opposite direction takeoff), parallel runways separated by less than 2,500 feet…" | A → B…I **4 min (240 s)**; B or D → B…I **3 min (180 s)**; C → E…I **3 min (180 s)** | **no** |
| a3 NOTE | "Apply paragraph 3-9-6, Same Runway Separation, subparagraph f, to parallel runways separated by less than 2,500 feet with runway thresholds offset by less than 500 feet." | | |
| a NOTE | "Aircraft conducting touch‐and‐go and stop‐and‐go operations are considered to be departing from an intersection." | | |
| b2 | "USA NOT APPLICABLE. The intersection is 500 feet or less from the departure point of the preceding aircraft and both aircraft are taking off in the same direction." | no interval within 152.4 m | |
| c4 | "Separation requirements in accordance with paragraph 3-9-6, Same Runway Separation, must also apply." | | |

### 2.3 3-9-8 Intersecting runway / intersecting flight path operations

| ¶ | quote | values | a judge needs | our data |
|---|---|---|---|---|
| b (lead) | "Separate departing aircraft from another aircraft using an intersecting runway by ensuring that the departure does not begin takeoff roll until one of the following exists:" | instant: follower's roll start | | **no** |
| b1 | "The preceding aircraft has departed and passed the intersection or is turning to avert any conflict." | — | leader's along-runway position vs the intersection point | position yes; intent no |
| b2 | "A preceding arriving aircraft" (a) "Is clear of the landing runway", (b) "Has completed landing roll and acknowledged the instruction to hold short of the intersection", (c) …"to exit the runway prior to intersection", (d) …"is observed turning at an exit point prior to the intersection", (e) "Has passed the intersection." | — | arrival's ground position | (e) from ground rows if present; (b)(c) instructions **no** |
| b3 | "USA/USAF/USN NOT APPLICABLE. An arriving aircraft has acknowledged a clearance to land and hold short of the intersecting runway…" (LAHSO, JO 7110.118) | | | **no** |
| b4 | "Separate aircraft taking off behind a departing or landing aircraft on an intersecting runway if flight paths will cross" | A → B…I 3 min (180 s); B or D → B…I 2 min (120 s); C → E…I 2 min (120 s); E → I 2 min (120 s) | CWT; crossing | yes (crossing: reading) |
| b4 NOTE | "Takeoff clearance to the following aircraft should not be issued until the appropriate time interval has passed after the preceding aircraft began takeoff roll." | from the leader's roll start | | **no** |

### 2.4 3-9-9 Nonintersecting converging runway operations

| ¶ | quote | values |
|---|---|---|
| a | "Separate departing aircraft from an aircraft using a nonintersecting runway when the flight paths intersect by ensuring that the departure does not begin takeoff roll until one of the following exists:" | |
| a1 | "The preceding aircraft has departed and crossed the departure runway, or is turning to avert any conflict" | |
| a2 | "A preceding arriving aircraft has completed the landing roll and will hold short of the projected intersection, passed the projected intersection, or has crossed over the departure runway" | |
| b | "If the extended centerline of a runway crosses a converging runway or the extended centerline of a converging runway at a distance of 1 NM or less from either departure end, apply the provisions of paragraph 3-9-8…" | 1 NM = 1,852 m; "unless the facility is using aids specified in a facility directive" (ADW, VRIP, cut-off points: **no**) |
| c | "Separate aircraft taking off behind a landing or departing aircraft on a converging runway if projected flight paths will cross" | the same four intervals as 3-9-8 b4 (180 / 120 / 120 / 120 s) |

(Reading) Whether any runway pair of our five airports is "nonintersecting converging" was not checked; README §4
lists only parallels and KMSY's intersecting pair.

## 3 Chapter 3 section 10: what an arrival needs relative to a departure

### 3.1 3-10-3 Same runway separation

| ¶ | quote | values (SI) | a judge needs | our data |
|---|---|---|---|---|
| a (lead) | "Separate an arriving aircraft from another aircraft using the same runway by ensuring that the arriving aircraft does not cross the landing threshold until one of the following conditions exists…" | instant: the **arrival's threshold crossing** | | **yes** (from 2 s positions) |
| a1 | "The other aircraft has landed and is clear of the runway." (arrival behind arrival; README §2.1) | | | |
| a2 | "The other aircraft has departed and crossed the runway end." | — | departure's position vs the runway end | yes |
| a2 (cont.) | "If you can determine distances by reference to suitable landmarks and the other aircraft is airborne, it need not have crossed the runway end if the following minimum distance from the landing threshold exists:" | | departure airborne; its distance from the landing threshold | yes |
| a2 (a)/(b) | "Category I aircraft landing behind Category I or II- 3,000 feet." / "Category II aircraft landing behind Category I or II- 4,500 feet." | 914.4 m / 1,371.6 m | SRS | yes |
| a2 (c) | "When either is a category III aircraft- 6,000 feet." | 1,828.8 m; **every jet pair** | SRS | yes |
| a3 | "When the succeeding aircraft is a helicopter or powered‐lift aircraft, visual separation may be applied in lieu of using distance minima." | | | |
| b | "Issue wake turbulence advisories, and the position, altitude if known, and the direction of flight of departing or arriving aircraft on the same runway or parallel runways separated by less than 2,500 feet to:" | **advisories only, no interval** for an arrival behind a departure on the same runway | | |

### 3.2 3-10-4 Intersecting runway / intersecting flight path operations

| ¶ | quote | values | a judge needs | our data |
|---|---|---|---|---|
| a (lead) | "…ensuring that the arriving aircraft does not cross the landing threshold or flight path of the other aircraft until one of the following conditions exists:" | instant: arrival's threshold or flight-path crossing | | yes |
| a1 | "The preceding aircraft has departed and passed the intersection/flight path or is airborne and turning to avert any conflict." | | departure's position vs the intersection | position yes; intent no |
| a2 | "A preceding arriving aircraft is clear of the landing runway, completed landing roll and will hold short of the intersection/flight path, or has passed the intersection/flight path." | | | partly (hold short: no) |
| b | LAHSO ("USA/USAF/USN NOT APPLICABLE. An arriving aircraft may be authorized to land and hold short…") | | | **no** |
| c | "Separate aircraft landing behind a departing aircraft on a crossing runway if the arrival will fly through the airborne path of the departure by the appropriate radar separation or the following intervals:" | A → B…I 3 min (180 s); B or D → B…I 2 min (120 s); C → E…I 2 min (120 s); E → I 2 min (120 s) — **or** the radar minimum | CWT; whether the arrival flies through the departure's airborne path | yes (reading: path test on tracks) |

## 4 Chapter 5 section 8: radar departures

### 4.1 When radar separation applies to a departure

| ¶ | quote | values |
|---|---|---|
| 5-5-1 b2 | "Radar separation may be applied between:" "An aircraft taking off and another radar identified aircraft when the aircraft taking off will be radar‐identified within 1 mile of the runway end." | 1 NM = 1,852 m past the runway end |
| 5-8-3 (lead) | "…in accordance with the following minima provided radar identification with the aircraft will be established within 1 mile of the takeoff runway end/helipad/vertipad and courses will diverge by at least the minimum required…" | |
| 5-5-4 g NOTE 1 | "The application of paragraph 5-8-3, Successive or Simultaneous Departures, satisfies this requirement." (the TBL 5-5-1 wake minimum) | |
| 5-5-7 a1(a) | "…aircraft are on same or crossing courses/assigned radar vectors and one aircraft has crossed the projected course of the other, and the angular difference between their courses… is at least 15 degrees." | passing or diverging: "all other approved separation may be discontinued" (5-5-7 a); 5-5-7 a3: TBL 5-5-1 still applies when wake separation is required |

(Reading) No paragraph read says at which instant a departure pair passes from the tower's runway rules (3-9, 3-10) or
the radar departure minima (5-8-3, 5-8-4) to the ordinary radar minimum of 5-5-4 a/b (3 NM) or 1,000 ft vertical
(4-5-1). 5-8-4 is the only one with a time: 3 NM "within 1 minute after takeoff".

### 4.2 5-8-3 Successive or simultaneous departures (TERMINAL)

| ¶ | quote | values (SI) | a judge needs | our data |
|---|---|---|---|---|
| a | "Between successive departures from the same runway/helipad/vertipad or parallel runways/takeoff courses separated by less than 2,500 feet- 1 mile if courses diverge by 15 degrees or more immediately after departure." | **1 NM (1,852 m)**; divergence ≥ 15°; turn starts ≤ 2 NM (3,704 m) from the DER (NOTE 1); centerlines < 762 m | both tracks after lift-off; distance from the DER | **yes** |
| a NOTE | "This procedure does not apply when wake turbulence separation is required." | then 3-9-6 f / TBL 5-5-1 | CWT | yes |
| b | "Between simultaneous departures departing in the same direction from parallel runways/takeoff courses, authorize simultaneous takeoffs if the centerlines/takeoff courses are separated by at least 2,500 feet and courses diverge by 15 degrees or more immediately after departure." | ≥ 762 m; ≥ 15°; **no distance minimum** | spacing; tracks | yes |
| c (lead) | "When both aircraft are flying an RNAV SID:" | | the SID | **no** |
| c1 | "Between successive departures from the same runway– 1 mile if courses diverge by 10 degrees or more immediately after departure." | 1,852 m; ≥ 10° | | no (RNAV SID) |
| c2 | "…authorize simultaneous takeoffs if the centerlines/takeoff courses are separated by at least 700 feet and less than 2,500 feet, courses diverge by 15 degrees or more, and departures are released in accordance with the release distance stagger stated in TBL 5-8-1" | 213.4–762 m; ≥ 15° | | no (RNAV SID) |
| TBL 5-8-1 | divergence "Immediately" / "No later than 5 NM" / "8 NM" / "11 NM" (from the further DER): minimum centerline separation 700 / 1020 / 1130 / 1360; release distance stagger 1000 / 2000 / 3000 / 4000 feet | 213.4 / 310.9 / 344.4 / 414.5 m (reading: the centerline column prints no unit; feet as in c2); stagger 304.8 / 609.6 / 914.4 / 1,219.2 m; 5 / 8 / 11 NM = 9,260 / 14,816 / 20,372 m | | |
| c3 | "…separated by at least 2,500 feet and courses diverge by 10 degrees or more immediately after departure." | ≥ 762 m; ≥ 10° | | no (RNAV SID) |
| d1 | "Nonintersecting runways. Authorize simultaneous takeoffs if runways diverge by 15 degrees or more." | ≥ 15° between runways | runway headings | yes |
| d2 | "Intersecting runways and/or takeoff courses that diverge by 15 degrees or more. Authorize takeoff of a succeeding aircraft when the preceding aircraft has passed the point of runway and/or takeoff course intersection." | | leader's position vs the intersection, at the follower's roll start | position yes; roll start **no** |
| d NOTE | "This procedure does not apply when wake turbulence separation is required." | | | |

### 4.3 5-8-4 Departure and arrival (TERMINAL)

| ¶ | quote | values (SI) | a judge needs | our data |
|---|---|---|---|---|
| 5-8-4 | "…separate a departing aircraft from an arriving aircraft on final approach by a minimum of 2 miles if separation will increase to a minimum of 3 miles (5 miles when 40 miles or more from the antenna) within 1 minute after takeoff." | **2 NM (3,704 m)**, rising to **3 NM (5,556 m) within 60 s** after take-off (5 NM = 9,260 m at ≥ 40 NM from the antenna) | distance at the roll start and up to take-off + 60 s | distance yes; roll start **no**; "takeoff" = lift-off (reading) |
| NOTE 1 | "This procedure permits a departing aircraft to be released so long as an arriving aircraft is no closer than 2 miles from the runway at the time. This separation is determined at the time the departing aircraft commences takeoff roll." | the 2 NM is the **arrival's distance from the runway** at the roll start | | |

### 4.4 5-8-5 Departures and arrivals on parallel or nonintersecting diverging runways (TERMINAL)

| ¶ | quote | values (SI) | a judge needs | our data |
|---|---|---|---|---|
| lead | "Authorize simultaneous operations between an aircraft departing on a runway and an aircraft on final approach to another parallel or nonintersecting diverging runway if the departure course diverges immediately by at least 30 degrees from the missed approach course until separation is applied and provided one of the following conditions is met:" | ≥ 30° from the **missed approach course** | departure track; the missed approach course | track yes; missed approach course from the approach chart (not in the scene data) |
| a | "When parallel runway thresholds are even, the runway centerlines are at least 2,500 feet apart." | ≥ 762 m | geometry | yes |
| b1 | "The arriving aircraft is approaching the nearer runway: the centerlines are at least 1,000 feet apart and the landing thresholds are staggered at least 500 feet for each 100 feet less than 2,500 the centerlines are separated." | ≥ 304.8 m; 152.4 m stagger per 30.48 m below 762 m | geometry | yes |
| b2 | "The arriving aircraft is approaching the farther runway: the runway centerlines separation exceeds 2,500 feet by at least 100 feet for each 500 feet the landing thresholds are staggered." | | geometry | yes |
| c | "When nonintersecting runways diverge by 15 degrees or more and runway edges do not touch." | ≥ 15° | geometry | yes |
| NOTE | "In the event of a missed approach by an aircraft requiring wake turbulence separation behind it, apply the procedures in paragraph 3-9-6… and/or paragraph 3-9-8… to ensure that the larger aircraft does not overtake or cross in front of an aircraft departing…" | | | |

(Arithmetic, on README §4's spacings) KRDU 3,498 ft and KSMF 5,982 ft meet 5-8-5 a with even thresholds; KSTL 11/29
vs 12R/30L (≈ 2,750 ft) and 11 vs 12L (≈ 4,037 ft) meet a. KSTL 12L/12R (≈ 1,290 ft) needs b1: (2,500 − 1,290) / 100
× 500 = 6,050 ft (1,844 m) of threshold stagger (whether the thresholds are staggered that much was not checked).
KSJC 12L/12R (699 ft) is below b1's 1,000 ft, so 5-8-5 does not apply there.

## 5 How a judge could read them (reading)

Everything in this section is **(reading)**: a proposal for S9, not the text.

**Pair classes.** By the two aircraft's runways (the departure's runway from S1, the arrival's runway in force R),
from the airport frame:
- *one runway*: one strip, either end (17L = 35R), and, for the wake intervals only, a parallel < 2,500 ft (3-9-6 f,
  3-10-3 b) — at < 700 ft (KSJC 699 ft) also for 3-9-6 g/k and the 5-5-4 g NOTE 2;
- *parallel ≥ 2,500 ft* (KRDU, KSMF, KSTL 11/29 against 12L/12R);
- *intersecting* (KMSY 02/20 × 11/29) and *converging* (none identified);
- the radar rule (3 NM / 1,000 ft) as today for every other pair and after the handover below.

**Checks on our data** (roll start unknown: each check that the text places at the roll start is placed at the
follower's lift-off, which is later — so the check is **lenient**, and this is stated in its output):

> **Correction (2026-11-22, recorded-traffic design S10).** "Lenient" is wrong for 5-8-4: an arrival on final comes
> nearer the runway every second, so the arrival's distance at the lift-off is SHORTER than at the roll start, and a
> check placed at the lift-off is STRICTER, not more lenient. The judge now places J6 at the roll start, estimated as
> the departure's estimated lift-off less one roll time of 32 s (the median of the 27 complete rolls in the audit), and
> the arrival's distance there as its distance now plus its ground speed times the time since the roll start. J5
> (3-10-3 a2) is judged as written. J9's 3-10-4 is not judged apart: a crossing pair is held by the radar rule, and
> 3-10-4 c's intervals need the departure's CWT category, which our departures do not carry.

| # | pair | check | text |
|---|---|---|---|
| J1 | departure behind departure, one runway | at the follower's lift-off: the leader has crossed the runway end, or is airborne and ≥ the SRS distance ahead (1,828.8 m for any SRS III; 914.4 / 1,371.6 m for SRS I/II) | 3-9-6 a |
| J2 | departure behind departure, wake | when the CWT pair is listed: lift-off interval ≥ 120 / 180 / 240 s (same direction f/g, opposite direction j/k), **or** distance at the follower's lift-off ≥ TBL 5-5-1 | 3-9-6 e–k |
| J3 | departure behind departure after lift-off, one runway or < 762 m | ≥ 1,852 m once both tracks diverge ≥ 15° within 3,704 m of the DER; otherwise the radar rule | 5-8-3 a |
| J4 | departures from parallels ≥ 762 m, same direction | no distance minimum while the tracks diverge ≥ 15°; otherwise the radar rule | 5-8-3 b |
| J5 | arrival behind departure, one runway | at the arrival's threshold crossing: the departure has crossed the runway end, or is airborne and ≥ 1,828.8 m (SRS III) from the landing threshold | 3-10-3 a2 |
| J6 | departure and arrival on final, one runway | at the departure's lift-off: arrival ≥ 3,704 m from the runway; ≥ 5,556 m by lift-off + 60 s (2026-11-22: judged at the estimated roll start, correction above) | 5-8-4 |
| J7 | departure behind arrival, one runway | the arrival is clear of the runway (beyond the edge) before the departure's lift-off — only where the arrival's record holds ground rows | 3-9-6 b |
| J8 | departure and arrival, parallel ≥ 762 m | the departure's track diverges ≥ 30° from the missed approach course (if the course is known), and the geometry meets 5-8-5 a/b; otherwise the radar rule | 5-8-5 |
| J9 | intersecting runways | at the arrival's threshold crossing (3-10-4 a1) or the departure's lift-off (3-9-8 b, lenient): the preceding aircraft has passed the intersection; the wake intervals of 3-9-8 b4 / 3-10-4 c (120 / 180 s) when the CWT pair is listed and the paths cross, or the radar minimum (3-10-4 c) | 3-9-8, 3-10-4 |
| J10 | handover | the runway rule governs a pair from the follower's lift-off until the follower passes 1 NM beyond the runway end (5-5-1 b2) or 60 s after lift-off (5-8-4), whichever the S9 design picks; afterwards the radar rule, with 5-5-7 a1 (diverged ≥ 15° and one has crossed the other's course) | 5-5-1, 5-5-7, 5-8-4 |

**Cannot be verified on our data:**
- the take-off roll start (every 3-9-6/3-9-8/3-9-9 condition and the 2 NM of 5-8-4 are stated at it; the wake
  intervals run from the leader's roll start, 3-9-6 e NOTE 2, 3-9-8 b4 NOTE);
- tower clearance times and 3-9-5's "reasonable assurance";
- an intersection departure (3-9-7: where the roll starts) and touch-and-go operations;
- the controller's intent ("turned to avert any conflict", "turning to avert any conflict");
- "suitable landmarks" (3-9-6 a, 3-10-3 a2) and the facility aids of 3-9-9 b;
- visual separation (3-9-6 a5, 3-10-3 a3, 7-2-1) — likely common in good weather at towered fields, so a rule-based
  judge can only be stricter than the tower;
- hold-short instructions and LAHSO (3-9-8 b2/b3, 3-10-4 a2/b), exit instructions;
- whether a SID is RNAV (5-8-3 c: 10° instead of 15°, TBL 5-8-1);
- radar identification within 1 NM of the runway end (5-5-1 b2, 5-8-3);
- pilot requests to deviate from an interval (3-9-6 m, 3-9-7 b1);
- the missed approach course (5-8-5) — not in the scene data; from the approach procedures if those records hold it;
- displaced thresholds (3-9-6 i) and threshold stagger (5-8-5 b) — runway data not checked;
- "airborne" itself: S1's lift-off is an estimate (ADS-B often starts a departure above the runway).
