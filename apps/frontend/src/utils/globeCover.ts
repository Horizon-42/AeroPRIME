/**
 * globeCover.ts
 * -------------
 * How far the page's panels cover each edge of the globe. A panel over the globe marks the edge it covers with
 * ``data-covers-globe="top" | "left" | "right" | "bottom"`` (the top bar, the left dock, the right inspector, the
 * bottom bar, the Solve editor); a camera framing reads the insets and puts what it frames in the free area between
 * them (`frameTrajectoryCamera` ``insets``). A panel not on screen (no size) covers nothing.
 */

/** CSS pixels covered at each edge of the canvas. */
export interface ScreenInsets {
  left: number;
  right: number;
  top: number;
  bottom: number;
}

export const COVERS_GLOBE = "data-covers-globe";

/** The insets the marked panels cover now, measured against ``canvas``. */
export function coveredInsets(canvas: HTMLCanvasElement, root: ParentNode = document): ScreenInsets {
  const box = canvas.getBoundingClientRect();
  const insets: ScreenInsets = { left: 0, right: 0, top: 0, bottom: 0 };
  for (const element of root.querySelectorAll<HTMLElement>(`[${COVERS_GLOBE}]`)) {
    const at = element.getBoundingClientRect();
    if (at.width === 0 || at.height === 0) continue;
    const edge = element.getAttribute(COVERS_GLOBE);
    if (edge === "left") insets.left = Math.max(insets.left, at.right - box.left);
    else if (edge === "right") insets.right = Math.max(insets.right, box.right - at.left);
    else if (edge === "top") insets.top = Math.max(insets.top, at.bottom - box.top);
    else if (edge === "bottom") insets.bottom = Math.max(insets.bottom, box.bottom - at.top);
    else throw new Error(`${COVERS_GLOBE} is top, left, right or bottom, not ${String(edge)}`);
  }
  return insets;
}
