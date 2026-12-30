// This file runs before every test suite.
// Use it to configure global test utilities or mock browser APIs.

// A Cesium Material (a drawn track's line, `scene/drawnTracks.ts`) checks its uniforms against the browser's image
// types; jsdom has none of them, so empty stand-ins let a material be made (no test draws one).
for (const name of ["ImageBitmap", "OffscreenCanvas"]) {
  if (!(name in globalThis)) Object.defineProperty(globalThis, name, { value: class {}, configurable: true });
}
