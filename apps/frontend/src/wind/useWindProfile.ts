import { useEffect } from "react";
import { fetchWindProfile, NoRecordedWind, uniformProfile } from "./windData";
import type { WindSource } from "./windSource";
import { publishWindShown } from "./windStores";

/** Publishes the wind of ``source`` (`windStores.useWindShown`): its profile once known, or the note why there is none;
 *  nothing for null and after the unmount. A source's wind stays shown until the next one's profile answers. */
export function useWindProfile(source: WindSource | null): void {
  useEffect(() => {
    if (source === null) {
      publishWindShown(null);
      return undefined;
    }
    const { caption } = source;
    if (source.kind === "none") {
      publishWindShown({ profile: null, caption, note: source.note, recorded: false });
      return undefined;
    }
    if (source.kind === "uniform") {
      publishWindShown({ profile: uniformProfile(source.wind), caption, note: null, recorded: false });
      return undefined;
    }
    let cancelled = false;
    fetchWindProfile(source.airport, source.utcS).then(
      (profile) => {
        if (cancelled) return;
        const known = profile.layers.some((layer) => layer.wind !== null);
        publishWindShown({ profile, caption, note: known ? null : "No wind recorded at this time.", recorded: true });
      },
      (error: unknown) => {
        if (cancelled) return;
        publishWindShown({
          profile: null,
          caption,
          note: error instanceof NoRecordedWind
            ? `No recorded wind for ${source.airport}.`
            : `Wind not available: ${error instanceof Error ? error.message : String(error)}`,
          recorded: false,
        });
      },
    );
    return () => {
      cancelled = true;
    };
  }, [source]);
  useEffect(() => () => publishWindShown(null), []);
}
