/**
 * procedureEntities/style.ts
 * --------------------------
 * The colours of the 3D procedure entities, the height each kind is lifted above its true altitude so coincident
 * surfaces do not z-fight (centreline 0, envelope 8 m … final surface status 110 m), and the entity id prefixes.
 */

import * as Cesium from "cesium";

export const PROCEDURE_SEGMENT_ENTITY_PREFIX = "procedure-segment-";
export const CENTERLINE_COLOR = Cesium.Color.CYAN.withAlpha(0.95);
export const PRIMARY_COLOR = Cesium.Color.DEEPSKYBLUE.withAlpha(0.18);
export const SECONDARY_COLOR = Cesium.Color.YELLOW.withAlpha(0.1);
export const LNAV_VNAV_OCS_PRIMARY_COLOR = Cesium.Color.MAGENTA.withAlpha(0.34);
export const LNAV_VNAV_OCS_SECONDARY_COLOR = Cesium.Color.MAGENTA.withAlpha(0.18);
export const LNAV_VNAV_OCS_EDGE_COLOR = Cesium.Color.MAGENTA.withAlpha(0.92);
export const LNAV_VNAV_OCS_SECONDARY_EDGE_COLOR = Cesium.Color.MAGENTA.withAlpha(0.62);
export const LNAV_VNAV_OCS_RIB_COLOR = Cesium.Color.MAGENTA.withAlpha(0.72);
export const PRECISION_FINAL_SURFACE_COLOR = Cesium.Color.MAGENTA.withAlpha(0.18);
export const FINAL_VERTICAL_REFERENCE_COLOR = Cesium.Color.CYAN.withAlpha(0.88);
export const FINAL_VERTICAL_REFERENCE_BAND_COLOR = Cesium.Color.CYAN.withAlpha(0.16);
export const SEGMENT_VERTICAL_PROFILE_AID_COLOR = Cesium.Color.DEEPSKYBLUE.withAlpha(0.13);
export const TURN_FILL_COLOR = Cesium.Color.ORANGE.withAlpha(0.22);
export const CONNECTOR_COLOR = Cesium.Color.ORANGE.withAlpha(0.06);
export const CONNECTOR_LINE_COLOR = Cesium.Color.ORANGE.withAlpha(0.92);
const FINAL_OEA_TAPER_MARKER_COLOR = Cesium.Color.YELLOW.withAlpha(0.96);
const FINAL_OEA_PFAF_MARKER_COLOR = Cesium.Color.LIME.withAlpha(0.98);
export const FINAL_OEA_PRIMARY_WIDTH_COLOR = Cesium.Color.DEEPSKYBLUE.withAlpha(0.92);
export const FINAL_OEA_SECONDARY_WIDTH_COLOR = Cesium.Color.YELLOW.withAlpha(0.88);
export const MISSED_SURFACE_COLOR = Cesium.Color.YELLOW.withAlpha(0.24);
export const MISSED_CA_ESTIMATED_SURFACE_COLOR = Cesium.Color.ORANGE.withAlpha(0.26);
export const MISSED_CONNECTOR_SURFACE_COLOR = Cesium.Color.ORANGE.withAlpha(0.18);
export const CA_COURSE_GUIDE_COLOR = Cesium.Color.ORANGE.withAlpha(0.98);
export const CA_CENTERLINE_COLOR = Cesium.Color.ORANGE.withAlpha(0.86);
export const CA_MAHF_CONNECTOR_COLOR = Cesium.Color.ORANGE.withAlpha(0.62);
export const TURNING_MISSED_DEBUG_COLOR = Cesium.Color.YELLOW.withAlpha(0.98);
export const TURNING_MISSED_DEBUG_SURFACE_COLOR = Cesium.Color.YELLOW.withAlpha(0.14);
export const TURNING_MISSED_PRIMITIVE_COLOR = Cesium.Color.ORANGE.withAlpha(0.78);
export const FINAL_SURFACE_STATUS_COLOR = Cesium.Color.ORANGE.withAlpha(0.9);
export const CA_ENDPOINT_COLOR = Cesium.Color.ORANGE.withAlpha(0.98);
export const OUTLINE_COLOR = Cesium.Color.CYAN.withAlpha(0.28);
export const ENVELOPE_HEIGHT_OFFSET_M = 8;
export const OEA_HEIGHT_OFFSET_M = 18;
export const FINAL_OEA_STATION_MARKER_HEIGHT_OFFSET_M = OEA_HEIGHT_OFFSET_M + 12;
export const FINAL_OEA_WIDTH_RIB_HEIGHT_OFFSET_M = FINAL_OEA_STATION_MARKER_HEIGHT_OFFSET_M + 3;
export const LNAV_VNAV_OCS_HEIGHT_OFFSET_M = 28;
export const LNAV_VNAV_OCS_EDGE_HEIGHT_OFFSET_M = LNAV_VNAV_OCS_HEIGHT_OFFSET_M + 2;
export const LNAV_VNAV_OCS_RIB_HEIGHT_OFFSET_M = LNAV_VNAV_OCS_HEIGHT_OFFSET_M + 3;
// The W OCS is drawn AT its height: the height is what it says (the masks' floor), never lifted for visibility.
export const PRECISION_FINAL_SURFACE_HEIGHT_OFFSET_M = 0;
export const FINAL_VERTICAL_REFERENCE_HEIGHT_OFFSET_M = 40;
export const FINAL_VERTICAL_REFERENCE_BAND_HEIGHT_OFFSET_M = 38;
export const SEGMENT_VERTICAL_PROFILE_HEIGHT_OFFSET_M = 44;
// The altitude-constraint marker sits AT its published altitude — that altitude is the
// datum the marker exists to communicate, so it must never be lifted in world space.
// (It used to carry a +46 m cosmetic lift, which read in 3D as the fix floating above an
// aircraft that had already crossed it, while the approach view — which applies no lift —
// showed the crossing correctly.) Depth-ordering against the coincident route centerline,
// which is what the lift really bought, is handled by disableDepthTestDistance on the dot
// and by eye-space offset on the label.
export const ALTITUDE_CONSTRAINT_LABEL_EYE_OFFSET_M = 46;
export const ALTITUDE_CONSTRAINT_LEADER_LENGTH_M = 34;
export const CONNECTOR_HEIGHT_OFFSET_M = 45;
export const ALIGNED_CONNECTOR_FILL_HEIGHT_OFFSET_M = ENVELOPE_HEIGHT_OFFSET_M + 4;
export const ALIGNED_CONNECTOR_LINE_HEIGHT_OFFSET_M = CONNECTOR_HEIGHT_OFFSET_M;
export const MISSED_SURFACE_HEIGHT_OFFSET_M = 58;
export const CA_COURSE_GUIDE_HEIGHT_OFFSET_M = 82;
export const CA_CENTERLINE_HEIGHT_OFFSET_M = 88;
export const CA_MAHF_CONNECTOR_HEIGHT_OFFSET_M = 90;
export const TURNING_MISSED_DEBUG_HEIGHT_OFFSET_M = 96;
export const FINAL_SURFACE_STATUS_HEIGHT_OFFSET_M = 110;
export const CA_ENDPOINT_HEIGHT_OFFSET_M = 92;
export const PROCEDURE_ANNOTATION_LABEL_PREFIX = "procedure-annotation-label-";
export const PROCEDURE_MEASUREMENT_LABEL_PREFIX = "procedure-measurement-label-";
export const FINAL_OEA_STATION_MARKERS = [
  {
    key: "pfaf-minus-03",
    label: "PFAF -0.3",
    stationNm: -0.3,
    description: "LNAV final OEA start and taper start.",
    pixelSize: 9,
    color: FINAL_OEA_TAPER_MARKER_COLOR,
  },
  {
    key: "pfaf",
    label: "PFAF",
    stationNm: 0,
    description: "PFAF station on the final approach course.",
    pixelSize: 11,
    color: FINAL_OEA_PFAF_MARKER_COLOR,
  },
  {
    key: "pfaf-plus-10",
    label: "PFAF +1.0",
    stationNm: 1,
    description: "LNAV final OEA taper end; fixed-width final OEA begins here.",
    pixelSize: 9,
    color: FINAL_OEA_TAPER_MARKER_COLOR,
  },
] as const;
