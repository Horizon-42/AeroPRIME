/**
 * procedureDetails/ProcedureDetailsCards.tsx
 * ------------------------------------------
 * The Procedures page's cards that read only what they are given: the reference links and the data notes (sidebar), the
 * focused branch's leg sequence (main), the focused fix, the final segment's vertical data and the key terms (inspector).
 * The page owns every selection; a card reports a hover or a click through its callbacks.
 */

import type {
  ProcedureChartManifestEntry,
  ProcedureDetailBranch,
  ProcedureDetailDocument,
  ProcedureDetailFix,
  ProcedureDetailLeg,
  ProcedureDetailVerticalProfile,
} from "../../data/procedureDetails";
import type { BuildDiagnostic } from "../../data/procedurePackage";
import type { ProcedureProtectionSurface } from "../../data/procedureProtectionSurfaces";
import {
  contextualTermDetails,
  formatContextualTermMeaning,
  formatTermBrief,
  isKnownGlossaryTerm,
  type TermGroup,
} from "../../data/procedureTerms";
import { navigateWithinApp } from "../../utils/navigation";
import { findFix } from "../../utils/procedureDetailsGeometry";
import type { FinalApproachSurfaceStatus } from "../../utils/procedureSurfaceGeometry";
import {
  branchDisplayLabel,
  branchTypeDisplayLabel,
  buildFaaChartUrl,
  focusedLegDescription,
  formatAltitudeFt,
  formatAngleDeg,
  formatCoordinate,
  formatFixKind,
  formatHeightFt,
  formatSurfaceTypes,
  formatVerticalBasis,
  legEndpointLabel,
  legRfMetadataLabels,
  legRoleLabel,
  roleMeaning,
} from "./text";

/** Links to the FAA's procedure search, the local chart PDF and the chart annotation page. */
export function ReferenceLinksCard({ procedureDocument, selectedAirportCode, researchAirportCode, localChart }: {
  procedureDocument: ProcedureDetailDocument;
  selectedAirportCode: string;
  researchAirportCode: string;
  localChart: ProcedureChartManifestEntry | null;
}) {
  return (
    <section className="procedure-details-card procedure-details-reference-card">
      <h3>Reference Links</h3>
      <div className="procedure-details-reference-list">
        <a
          href={buildFaaChartUrl(researchAirportCode)}
          target="_blank"
          rel="noreferrer"
          className="procedure-details-link-button"
        >
          Open FAA Procedure Search
        </a>
        {localChart ? (
          <>
            <a
              href={localChart.url}
              target="_blank"
              rel="noreferrer"
              className="procedure-details-link-button is-secondary"
            >
              Open Local Chart PDF
            </a>
            {procedureDocument && selectedAirportCode ? (
              <button
                type="button"
                className="procedure-details-link-button is-secondary"
                onClick={() =>
                  navigateWithinApp(
                    `#chart-annotated?airport=${selectedAirportCode}&procedure=${procedureDocument.procedureUid}`,
                  )
                }
              >
                Annotate on Chart
              </button>
            ) : null}
          </>
        ) : (
          <p className="procedure-details-muted">
            No local chart PDF published yet.
          </p>
        )}
      </div>
    </section>
  );
}

/** The procedure's warnings and simplifications, and the focused branch's surface states and build diagnostics; nothing
 *  when there are none. */
export function DataNotesCard({
  procedureDocument, focusedBranchWarnings, focusedMissingFinalSurfaceStatuses, focusedMissedSectionSurfaces,
  focusedRenderDiagnostics,
}: {
  procedureDocument: ProcedureDetailDocument;
  focusedBranchWarnings: string[];
  focusedMissingFinalSurfaceStatuses: FinalApproachSurfaceStatus[];
  focusedMissedSectionSurfaces: ProcedureProtectionSurface[];
  focusedRenderDiagnostics: BuildDiagnostic[];
}) {
  if (
    procedureDocument.validation.knownSimplifications.length === 0 &&
    procedureDocument.provenance.warnings.length === 0 &&
    focusedBranchWarnings.length === 0 &&
    focusedMissingFinalSurfaceStatuses.length === 0 &&
    focusedMissedSectionSurfaces.length === 0 &&
    focusedRenderDiagnostics.length === 0
  ) return null;
  return (
    <section className="procedure-details-card procedure-details-reference-card">
      <p className="procedure-details-overview-label">Data Notes</p>
      <ul className="procedure-details-note-list">
        {focusedBranchWarnings.map((warning) => (
          <li key={`branch-${warning}`}>{warning}</li>
        ))}
        {procedureDocument.provenance.warnings.map((warning) => (
          <li key={`provenance-${warning}`}>{warning}</li>
        ))}
        {procedureDocument.validation.knownSimplifications.map((warning) => (
          <li key={`simplification-${warning}`}>{warning}</li>
        ))}
        {focusedMissingFinalSurfaceStatuses.map((status) => (
          <li key={`surface-status-${status.segmentId}`}>
            <strong>Final surface status</strong>
            : built: {formatSurfaceTypes(status.constructedSurfaceTypes)}; not built:{" "}
            {formatSurfaceTypes(status.missingSurfaceTypes)}
          </li>
        ))}
        {focusedMissedSectionSurfaces.map((surface) => (
          <li key={`missed-surface-status-${surface.segmentId}`}>
            <strong>Missed section status</strong>
            : {surface.kind.replace(/_/g, " ")} {surface.status}; vertical{" "}
            {surface.vertical.origin.replace(/_/g, " ").toLowerCase()}
          </li>
        ))}
        {focusedRenderDiagnostics.map((diagnostic, index) => (
          <li key={`diagnostic-${diagnostic.code}-${diagnostic.segmentId ?? ""}-${diagnostic.legId ?? ""}-${index}`}>
            <strong>
              {diagnostic.severity} {diagnostic.code}
            </strong>
            : {diagnostic.message}
          </li>
        ))}
      </ul>
    </section>
  );
}

/** The focused branch: the branch pills, its final surfaces' states and one card per leg (hover previews the leg's end
 *  fix, a click selects it). */
export function FocusedSequenceCard({
  procedureDocument, focusedBranch, focusedBranchId, focusedLeg, focusedLegs, focusedFixId, focusedFinalSurfaceStatuses,
  setPreviewBranchId, clearPreview, handleSelectBranch, handlePreviewFix, handleSelectFix,
}: {
  procedureDocument: ProcedureDetailDocument;
  focusedBranch: ProcedureDetailBranch | null;
  focusedBranchId: string | null;
  focusedLeg: ProcedureDetailLeg | null;
  focusedLegs: ProcedureDetailLeg[];
  focusedFixId: string | null;
  focusedFinalSurfaceStatuses: FinalApproachSurfaceStatus[];
  setPreviewBranchId: (branchId: string | null) => void;
  clearPreview: () => void;
  handleSelectBranch: (branchId: string) => void;
  handlePreviewFix: (fixId: string | null, branchId: string | null) => void;
  handleSelectFix: (fixId: string, branchId: string) => void;
}) {
  return (
    <section className="procedure-details-card procedure-details-sequence-card">
      <div className="procedure-details-card-head">
        <div>
          <p className="procedure-details-overview-label">Focused Sequence</p>
          <h3>
            {focusedBranch
              ? `${branchDisplayLabel(focusedBranch)} · ${branchTypeDisplayLabel(
                  focusedBranch,
                )}`
              : "Choose a branch"}
          </h3>
        </div>
        {focusedLeg ? (
          <span className="procedure-details-meta-pill">
            Leg {focusedLeg.sequence}
          </span>
        ) : null}
      </div>

      <div className="procedure-details-branch-pills">
        {procedureDocument.branches.map((branch) => (
          <button
            type="button"
            key={branch.branchId}
            className={`procedure-details-branch-pill ${
              branch.branchId === focusedBranchId ? "is-active" : ""
            }`}
            onMouseEnter={() => setPreviewBranchId(branch.branchId)}
            onMouseLeave={clearPreview}
            onClick={() => handleSelectBranch(branch.branchId)}
          >
            <strong>{branchDisplayLabel(branch)}</strong>
            <span>{branchTypeDisplayLabel(branch)}</span>
          </button>
        ))}
      </div>

      {focusedFinalSurfaceStatuses.length > 0 ? (
        <div className="procedure-details-surface-status-row">
          {focusedFinalSurfaceStatuses.map((status) => (
            <div
              key={status.segmentId}
              className={`procedure-details-surface-status ${
                status.missingSurfaceTypes.length > 0 ? "has-missing" : ""
              }`}
            >
              <strong>Final surfaces</strong>
              <span>
                Built: {formatSurfaceTypes(status.constructedSurfaceTypes)}
              </span>
              {status.missingSurfaceTypes.length > 0 ? (
                <span>
                  Not built: {formatSurfaceTypes(status.missingSurfaceTypes)}
                </span>
              ) : null}
            </div>
          ))}
        </div>
      ) : null}

      {focusedBranch ? (
        <div className="procedure-details-leg-stack">
          {focusedLegs.map((leg) => {
            const endFix = findFix(procedureDocument, leg.path.endFixRef);
            const isActive = leg.path.endFixRef === focusedFixId;
            const endpointLabel = legEndpointLabel(leg, endFix);
            const roleLabel = legRoleLabel(leg);
            const rfMetadataLabels = legRfMetadataLabels(leg);
            return (
              <button
                type="button"
                key={leg.legId}
                className={`procedure-details-leg-card ${
                  isActive ? "is-active" : ""
                }`}
                onMouseEnter={() =>
                  handlePreviewFix(leg.path.endFixRef, focusedBranch.branchId)
                }
                onMouseLeave={clearPreview}
                onClick={() =>
                  handleSelectFix(leg.path.endFixRef, focusedBranch.branchId)
                }
              >
                <span className="procedure-details-leg-seq">{leg.sequence}</span>
                <div className="procedure-details-leg-main">
                  <div className="procedure-details-leg-title-row">
                    <strong>{endpointLabel}</strong>
                    {roleLabel !== endpointLabel ? (
                      <span className="procedure-details-leg-role">{roleLabel}</span>
                    ) : null}
                  </div>
                  <p>{focusedLegDescription(leg)}</p>
                </div>
                <div className="procedure-details-leg-meta">
                  <span>{leg.path.pathTerminator}</span>
                  <span>
                    {formatAltitudeFt(
                      leg.constraints.geometryAltitudeFt ??
                        leg.constraints.altitude?.valueFt,
                    )}
                  </span>
                  {rfMetadataLabels.map((label) => (
                    <span key={label}>{label}</span>
                  ))}
                </div>
              </button>
            );
          })}
        </div>
      ) : (
        <p>Select a branch to see its coded flow.</p>
      )}
    </section>
  );
}

/** The focused fix: what its role means, its position, elevation and altitudes, the branches using it. */
export function FocusedFixCard({
  focusedFix, isPreviewMode, activeGlossaryTerm, setSelectedGlossaryTerm, focusedFixProcedureAltitudeFt,
  focusedFixProfileAltitudeFt, focusedFixHasProfileRepair, focusedFixBranches,
}: {
  focusedFix: ProcedureDetailFix | null;
  isPreviewMode: boolean;
  activeGlossaryTerm: string | null;
  setSelectedGlossaryTerm: (term: string) => void;
  focusedFixProcedureAltitudeFt: number | null;
  focusedFixProfileAltitudeFt: number | null;
  focusedFixHasProfileRepair: boolean;
  focusedFixBranches: ProcedureDetailBranch[];
}) {
  return (
    <section className="procedure-details-card procedure-details-focus-card">
      <div className="procedure-details-card-head">
        <div>
          <p className="procedure-details-overview-label">Focused Fix</p>
          <h3>{focusedFix?.ident ?? "Choose a fix"}</h3>
        </div>
        {focusedFix ? (
          <span className="procedure-details-meta-pill">
            {isPreviewMode ? "Preview" : "Locked"}
          </span>
        ) : null}
      </div>

      {focusedFix ? (
        <div className="procedure-details-fix-inspector">
          <p>{roleMeaning(focusedFix.roleHints[0] ?? focusedFix.kind)}</p>
          <div className="procedure-details-term-chip-row">
            {focusedFix.roleHints.map((role) => (
              <button
                key={role}
                type="button"
                className={`procedure-details-term-chip ${
                  activeGlossaryTerm === role ? "is-active" : ""
                }`}
                onClick={() => setSelectedGlossaryTerm(role)}
              >
                {formatTermBrief(role)}
              </button>
            ))}
          </div>

          <dl className="procedure-details-definition-list">
            <div>
              <dt>Kind</dt>
              <dd>{formatFixKind(focusedFix.kind)}</dd>
            </div>
            <div>
              <dt>Latitude</dt>
              <dd>{formatCoordinate(focusedFix.position?.lat)}</dd>
            </div>
            <div>
              <dt>Longitude</dt>
              <dd>{formatCoordinate(focusedFix.position?.lon)}</dd>
            </div>
            <div>
              <dt>Surveyed elevation</dt>
              <dd>{formatAltitudeFt(focusedFix.elevationFt)}</dd>
            </div>
            <div>
              <dt>Procedure altitude</dt>
              <dd>{formatAltitudeFt(focusedFixProcedureAltitudeFt)}</dd>
            </div>
            {focusedFixHasProfileRepair ? (
              <div>
                <dt>Profile altitude</dt>
                <dd>{formatAltitudeFt(focusedFixProfileAltitudeFt)}</dd>
              </div>
            ) : null}
            <div>
              <dt>Role hints</dt>
              <dd>{focusedFix.roleHints.join(", ") || "Not available"}</dd>
            </div>
            <div>
              <dt>Used by branches</dt>
              <dd>
                {focusedFixBranches.map((branch) => branchDisplayLabel(branch)).join(", ") ||
                  "No branch mapping"}
              </dd>
            </div>
          </dl>
          {focusedFix.elevationFt === null &&
          typeof focusedFixProcedureAltitudeFt === "number" ? (
            <p className="procedure-details-fix-data-note">
              This fix has no surveyed elevation in the fix coordinate record. The
              vertical profile uses the published procedure altitude constraint instead.
            </p>
          ) : null}
        </div>
      ) : (
        <p>Hover or click a fix to inspect it here.</p>
      )}
    </section>
  );
}

/** The final segment's GPA, TCH and their source in the CIFP. */
export function FinalVerticalDataCard({ primaryVerticalProfile }: {
  primaryVerticalProfile: ProcedureDetailVerticalProfile | null;
}) {
  return (
    <section className="procedure-details-card">
      <h3>Final Vertical Data</h3>
      <dl className="procedure-details-definition-list">
        <div>
          <dt>GPA</dt>
          <dd>{formatAngleDeg(primaryVerticalProfile?.glidepathAngleDeg)}</dd>
        </div>
        <div>
          <dt>TCH</dt>
          <dd>{formatHeightFt(primaryVerticalProfile?.thresholdCrossingHeightFt)}</dd>
        </div>
        <div>
          <dt>Basis</dt>
          <dd>{primaryVerticalProfile ? formatVerticalBasis(primaryVerticalProfile.basis) : "Not available"}</dd>
        </div>
        <div>
          <dt>Path point source</dt>
          <dd>
            {typeof primaryVerticalProfile?.pathPointSourceLine === "number"
              ? `FAACIFP18 line ${primaryVerticalProfile.pathPointSourceLine}`
              : "Not available"}
          </dd>
        </div>
      </dl>
      <p className="procedure-details-fix-data-note">
        GPA/TCH values come from CIFP vertical metadata when available and control
        whether GPA/TCH-based final surfaces can be constructed.
      </p>
    </section>
  );
}

/** The terms of the procedure, the focused fix and branch, grouped; the active one opens its definition and references. */
export function KeyTermsCard({ glossaryTermGroups, activeGlossaryTerm, procedureDocument, setSelectedGlossaryTerm }: {
  glossaryTermGroups: TermGroup[];
  activeGlossaryTerm: string | null;
  procedureDocument: ProcedureDetailDocument;
  setSelectedGlossaryTerm: (term: string) => void;
}) {
  return (
    <section className="procedure-details-card procedure-details-terms-card">
      <h3>Key Terms</h3>
      <p className="procedure-details-section-intro">
        Terms are grouped by chart role, procedure capability, and coded path behavior.
      </p>
      <div className="procedure-details-term-groups">
        {glossaryTermGroups.map((group) => (
          <div key={group.id} className="procedure-details-term-group">
            <h4>{group.title}</h4>
            <div className="procedure-details-term-chip-row">
              {group.terms.map((term) => {
                const isActiveTerm = activeGlossaryTerm === term;
                const hasDefinition = isKnownGlossaryTerm(term);
                const details = contextualTermDetails(term, procedureDocument);
                return (
                  <article
                    key={`${group.id}-${term}`}
                    className={`procedure-details-term-card ${
                      isActiveTerm ? "is-active" : ""
                    } ${hasDefinition ? "" : "is-identifier"}`}
                  >
                    <button
                      type="button"
                      className="procedure-details-term-chip"
                      onClick={() => setSelectedGlossaryTerm(term)}
                    >
                      <span>{formatTermBrief(term)}</span>
                      <small>{formatContextualTermMeaning(term, procedureDocument)}</small>
                    </button>
                    {isActiveTerm ? (
                      <div className="procedure-details-term-inline-definition">
                        <p>{details.definition}</p>
                        {details.references.length > 0 ? (
                          <div className="procedure-details-term-references">
                            <span>References</span>
                            {details.references.map((reference) => (
                              <a
                                key={`${term}-${reference.url}`}
                                href={reference.url}
                                target="_blank"
                                rel="noreferrer"
                              >
                                {reference.label}
                              </a>
                            ))}
                          </div>
                        ) : null}
                      </div>
                    ) : null}
                  </article>
                );
              })}
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}
