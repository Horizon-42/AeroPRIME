/** Fly's wind across airports (`useFlyWind`): the picked start belongs to the days it was picked among. */
import { act, renderHook, waitFor } from "@testing-library/react";
import { expect, it, vi } from "vitest";

const { fetchWindDays } = vi.hoisted(() => ({ fetchWindDays: vi.fn() }));
vi.mock("../windData", async (importOriginal) => ({ ...(await importOriginal<typeof import("../windData")>()), fetchWindDays }));
vi.mock("../../context/AppContext", () => ({ useApp: () => ({ windOn: true, setWindOn: () => undefined }) }));

import { useFlyWind } from "../useFlyWind";

it("drops a picked start with its airport: no wind while the days load, then the first day's noon", async () => {
  const day = 1_779_062_400;
  fetchWindDays.mockResolvedValue([day, day + 86_400]);
  const { result, rerender } = renderHook(({ airport }) => useFlyWind(airport), { initialProps: { airport: "KRDU" } });
  await waitFor(() => expect(result.current.setting).toEqual({ kind: "field", airport: "KRDU", startUtcS: day + 43_200 }));
  act(() => result.current.setStart(day + 86_400));
  expect(result.current.setting).toMatchObject({ startUtcS: day + 86_400 });
  rerender({ airport: "KSMF" });
  await waitFor(() => expect(result.current.setting).toEqual({ kind: "field", airport: "KSMF", startUtcS: day + 43_200 }));
  rerender({ airport: "KRDU" });
  expect(result.current.setting).toBeNull();
  await waitFor(() => expect(result.current.setting).toEqual({ kind: "field", airport: "KRDU", startUtcS: day + 43_200 }));
});
