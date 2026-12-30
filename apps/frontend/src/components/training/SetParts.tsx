/**
 * SetParts.tsx
 * ------------
 * The parts of the left panel every stage's session shows the same way (outline §6.2 items 1, 3, 5): the set block — the
 * choice of set, the chosen set's whole name, a SMOKE tag and the set's one line, what landed, which opens the details
 * page (the set and the models' statistics: the user, 2026-11-15, one way in, nothing said twice); the list of items
 * under its heading, with the same four columns (the callsign, the runway, the stratum or the window's kind, the outcomes
 * of the item's own sentences); and the details page's first section.
 */

import type { MouseEvent } from "react";
import { DetailsLink } from "./PanelParts";

/** A set in the chooser: its id, its name (`trainingSetNames`), its count of items, whether its source says smoke. */
export interface SetChoice {
  id: string;
  name: string;
  count: string;
  smoke: boolean;
}

/** The details page's context line: the airport and the chosen set by name and count. */
export function detailsContext(airport: string, choices: readonly SetChoice[], setId: string | null): string {
  const chosen = choices.find((item) => item.id === setId);
  return chosen === undefined ? `${airport} · no set` : `${airport} · ${chosen.name} · ${chosen.count}`;
}

/** A set as the chooser writes it: its name and its count. */
function setChoiceText(item: SetChoice): string {
  return `${item.name} · ${item.count}`;
}

/** ``landed``: the set's sentences that landed, by sentence kind — null while the set loads (the line opens the details
 *  page on the statistics). */
export function SetChooser({ sets, setId, onChange, landed, onOpenDetails }: {
  sets: SetChoice[]; setId: string | null; onChange: (id: string) => void;
  landed: string | null; onOpenDetails: (event: MouseEvent<HTMLElement>) => void;
}) {
  const chosen = sets.find((item) => item.id === setId) ?? null;
  return (
    <>
      <label className="training-field">
        <span>Set</span>
        <select value={setId ?? ""} onChange={(event) => onChange(event.target.value)} disabled={sets.length < 2}>
          {sets.map((item) => <option key={item.id} value={item.id}>{setChoiceText(item)}</option>)}
        </select>
      </label>
      {/* the chosen set's whole name, which a select cannot wrap (display audit DA28, the user's choice) */}
      {chosen === null ? null : (
        <p className="training-set-name">
          {chosen.smoke ? <span className="training-set-smoke" title="the set's source says smoke: not a result">SMOKE</span> : null}
          <span className="training-set-name-text">{setChoiceText(chosen)}</span>
        </p>
      )}
      {chosen === null || landed === null ? null : (
        <ul className="training-details-links training-set-landed" aria-label="The set">
          <DetailsLink name="Landed" summary={landed} onOpen={onOpenDetails} />
        </ul>
      )}
    </>
  );
}

/** One item of the list: the four columns, the outcomes of its own sentences in the last column's tooltip. */
export interface ItemChoice {
  key: string;
  callsign: string;
  runway: string;
  runwayTitle?: string;
  stratum: string;
  landed: number;
  of: number;
  /** After the count (stage C: the other aircraft). */
  more?: string;
  outcomes: string;
  title: string;
}

/** The list under its heading (``heading``: "Flights" or "Windows"). */
export function ItemList({ heading, items, active, onSelect }: {
  heading: string; items: ItemChoice[]; active: string | null; onSelect: (key: string) => void;
}) {
  return (
    <>
      <h3 className="training-list-heading">{heading}</h3>
      <ul className="training-flight-list" aria-label={heading}>
        {items.map((item) => (
          <li key={item.key}>
            <button type="button" className={item.key === active ? "active" : undefined} title={item.title} onClick={() => onSelect(item.key)}>
              <span className="training-flight-callsign">{item.callsign}</span>
              <span className="training-flight-runway" title={item.runwayTitle}>{item.runway}</span>
              <span className="training-flight-stratum">{item.stratum}</span>
              <span className="training-flight-executor" title={item.outcomes}>
                {item.landed}/{item.of} landed{item.more ? ` · ${item.more}` : ""}
              </span>
            </button>
          </li>
        ))}
      </ul>
    </>
  );
}

/** "The set" (outline §6.2 item 3): the set's ID and one line of provenance — the run the set was made
 *  from, by name (`trainingSetNames.runName`: no path, display audit DA3) — and what its windows are. */
export function ExperimentSection({ setId, provenance, windows }: {
  setId: string;
  /** What the set was made from, e.g. "the campaign post_grpo_spread_r24". */
  provenance: string;
  /** What the set's windows are (stages C and D: drawn, or a window list's and what chose them), or null. */
  windows: string | null;
}) {
  return (
    <>
      <p className="training-details-provenance">Set <code>{setId}</code>, made from {provenance}.</p>
      {windows === null ? null : <p className="training-details-lede">{windows}</p>}
    </>
  );
}
