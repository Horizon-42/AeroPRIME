/**
 * TrackVisibilityList.tsx
 * -----------------------
 * A list of tracks, each a checkbox that draws it in 3D or not, its colour and its name (Fly's flight history and
 * dynamics comparison).
 */

export interface ListedTrack {
  key: string;
  label: string;
  css: string;
}

/** ``hiddenKeys`` with ``key`` shown when it is hidden, else hidden. */
export function toggledKeys(hiddenKeys: readonly string[], key: string): string[] {
  return hiddenKeys.includes(key) ? hiddenKeys.filter((other) => other !== key) : [...hiddenKeys, key];
}

interface TrackVisibilityListProps {
  /** The list's accessible name. */
  label: string;
  tracks: ListedTrack[];
  hiddenKeys: readonly string[];
  onChange: (hiddenKeys: string[]) => void;
}

export default function TrackVisibilityList({ label, tracks, hiddenKeys, onChange }: TrackVisibilityListProps) {
  return (
    <ul className="dyncmp-panel-legend" aria-label={label}>
      {tracks.map((track) => {
        const isHidden = hiddenKeys.includes(track.key);
        return (
          <li key={track.key}>
            <label className={`dyncmp-legend-item${isHidden ? " is-hidden" : ""}`} title={track.label}>
              <input type="checkbox" checked={!isHidden} onChange={() => onChange(toggledKeys(hiddenKeys, track.key))} />
              <span className="dyncmp-legend-swatch" style={{ background: track.css }} />
              <span className="dyncmp-legend-label">{track.label}</span>
            </label>
          </li>
        );
      })}
    </ul>
  );
}
