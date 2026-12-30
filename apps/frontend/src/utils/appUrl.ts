/**
 * The page's own URL parameters, read in one place.
 *
 * A page opened inside the app keeps its parameters in the hash (`#procedure-details?airport=KSTL`), a page opened
 * directly in the search (`/procedure-details?airport=KSTL`): both are read, the search first.
 */

/** The page's parameters: the URL's search, then the hash's query for each key the search does not have. */
export function appSearchParams(): URLSearchParams {
  const search = new URLSearchParams(window.location.search);
  const hashQuery = window.location.hash.split("?")[1];
  if (hashQuery) {
    new URLSearchParams(hashQuery).forEach((value, key) => {
      if (!search.has(key)) search.set(key, value);
    });
  }
  return search;
}

/** The URL parameter that opens the developer view: `?dev=1`. */
export const DEVELOPER_VIEW_PARAM = "dev";

/**
 * Whether the page is in the developer view (`?dev=1`): controls and counts for development that users do not see —
 * Procedures' Debug display level and its 3D status counts (display audit Q3).
 */
export function isDeveloperView(): boolean {
  return appSearchParams().get(DEVELOPER_VIEW_PARAM) === "1";
}

/**
 * ``url`` (a path with its query, or a hash `#page?query`) carrying the developer view on when the page is in it — so
 * the view survives a move inside the app and a page that rewrites its own URL; ``url`` unchanged otherwise.
 */
export function keepDeveloperView(url: string): string {
  if (!isDeveloperView()) return url;
  if (url.startsWith("#")) {
    const [page, query = ""] = url.split("?");
    const params = new URLSearchParams(query);
    params.set(DEVELOPER_VIEW_PARAM, "1");
    return `${page}?${params.toString()}`;
  }
  const target = new URL(url, window.location.href);
  target.searchParams.set(DEVELOPER_VIEW_PARAM, "1");
  return `${target.pathname}${target.search}${target.hash}`;
}
