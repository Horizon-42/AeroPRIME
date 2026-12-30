/**
 * ApproachViewToggle.tsx
 * -----------------------
 * A small toggle button that opens/closes the 2D approach PROFILE page
 * (ApproachViewPanel) for a given runway. It is the one source for this
 * control, used from every dock that needs it — the Evaluation dock (governing the global
 * landing runway) and the bottom-right Procedures panel (per runway group).
 *
 * The approach view renders only when `isApproachViewOpen && selectedRunway`, so opening
 * FOCUSES the global selection on the governed runway (matching the Procedures panel's
 * long-standing focus-on-open convention).
 * The button is disabled when it governs no runway (the page can't render without one).
 * `open` additionally requires a non-null global selection: `runwayMatchesSelection`
 * treats null as match-all (filter semantics), but with no selection the approach view
 * renders nothing, so no toggle may claim it as open.
 */

import { useApp } from "../context/AppContext";
import { bareRunwayIdent, runwayMatchesSelection } from "../utils/runwayIdent";

interface ApproachViewToggleProps {
  /** The runway this toggle governs (either spelling), or `null` when none is available. */
  runwayIdent: string | null;
  /** Extra classes appended to the shared button class (e.g. dock-specific layout). */
  className?: string;
}

export default function ApproachViewToggle({
  runwayIdent,
  className,
}: ApproachViewToggleProps) {
  const { selectedRunway, setSelectedRunway, isApproachViewOpen, setApproachViewOpen } = useApp();

  const open =
    isApproachViewOpen &&
    runwayIdent !== null &&
    selectedRunway !== null &&
    runwayMatchesSelection(selectedRunway, runwayIdent);

  const toggle = () => {
    if (runwayIdent === null) return;
    if (open) {
      setApproachViewOpen(false);
      return;
    }
    setSelectedRunway(bareRunwayIdent(runwayIdent));
    setApproachViewOpen(true);
  };

  return (
    <button
      type="button"
      className={`approach-view-toggle-button${open ? " active" : ""}${className ? ` ${className}` : ""}`}
      aria-pressed={open}
      disabled={runwayIdent === null}
      title={
        runwayIdent === null
          ? "Select a landing runway to view its approach view"
          : "Open the runway's 2D approach view (side + plan)"
      }
      onClick={toggle}
    >
      {open ? "Hide view" : "View"}
    </button>
  );
}
