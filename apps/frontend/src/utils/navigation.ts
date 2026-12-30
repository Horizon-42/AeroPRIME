import { keepDeveloperView } from "./appUrl";

/** Moves to ``url`` inside the app (the developer view kept, `keepDeveloperView`). */
export function navigateWithinApp(url: string, mode: "push" | "replace" = "push"): void {
  const method = mode === "replace" ? "replaceState" : "pushState";
  window.history[method]({}, "", keepDeveloperView(url));
  window.dispatchEvent(new PopStateEvent("popstate"));
}
