// @vitest-environment happy-dom
import { beforeEach, describe, expect, it, vi } from "vitest";

import type { FabOptions, FabPlan } from "../lib/ipc";
import { freshStore, source } from "../testing/fixtures";

const SVG = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><path d="M0 0h10v10z" fill="#ff0000"/></svg>';
const asked: FabOptions[] = [];
let inks = ["#ff0000", "#0000ff"];

vi.mock("../lib/ipc", async (original) => {
  const real = await original<typeof import("../lib/ipc")>();
  const layer = (hex: string) => ({ name: hex, hex, svg: SVG, problemsSvg: SVG, gcode: "", nodes: 3, parts: 1, cutMm: 100, areaMm2: 50, materialMm: [10, 10] as [number, number] });
  return {
    ...real,
    api: {
      ...real.api,
      fabAnalyze: async () => ({ sizePx: [10, 10], aspect: 1, items: 1, nodes: 3, unsupported: [], colours: inks.map((hex) => ({ hex, coverage: 0.5, background: false, gradient: false, translucent: false })) }),
      fabPrepare: async (_svg: string, o: FabOptions): Promise<FabPlan> => {
        asked.push(structuredClone(o));
        return { layers: o.include.map(layer), previewSvg: SVG, problemsSvg: SVG, combinedSvg: SVG, dxf: "", sizeMm: [10, 10], designMm: [10, 10], matMm: null, largestMm: null, joined: o.maxColours === 1 ? [[inks[1], inks[0]]] : [], cuttable: 2, checks: [] } as FabPlan;
      },
    },
  };
});

const last = () => asked[asked.length - 1];
const settle = () => new Promise((r) => setTimeout(r, 5));

describe("the Fabricate tab", () => {
  beforeEach(() => {
    asked.length = 0;
    inks = ["#ff0000", "#0000ff"];
    document.body.replaceChildren();
  });

  const open = async () => {
    const { createFabricate } = await import("./fabricate");
    const st = freshStore();
    st.set({ tab: "fabricate" });
    const el = createFabricate(st);
    document.body.append(el);
    return { st, el };
  };

  it("takes the trace that arrives after it was opened, and follows the next one", async () => {
    const { st, el } = await open();
    expect(el.querySelector<HTMLElement>(".fabstart")?.hidden).toBe(false);
    st.set({ source: source(), svg: SVG });
    await settle();
    expect(el.querySelector<HTMLElement>(".fabstart")?.hidden).toBe(true);
    expect(last()).toMatchObject({ mode: "layered", include: inks });
    st.set({ svg: SVG.replace("h10", "h9") });
    await settle();
    expect(asked).toHaveLength(2);
  });

  it("keeps the colours chosen when the same drawing is traced again", async () => {
    const { st, el } = await open();
    st.set({ source: source(), svg: SVG });
    await settle();
    el.querySelector<HTMLElement>('[data-ctl="cut:#0000ff"]')?.click();
    await settle();
    st.set({ svg: SVG.replace("h10", "h9") });
    await settle();
    expect(last()?.include).toEqual(["#ff0000"]);
    // Gone from the drawing, a colour is no choice: everything in it is cut again.
    inks = ["#00ff00", "#0000ff"];
    st.set({ svg: SVG.replace("h10", "h8") });
    await settle();
    expect(last()?.include).toEqual(inks);
  });

  it("leaves the keyboard where it was when the controls are drawn again", async () => {
    const { st, el } = await open();
    st.set({ source: source(), svg: SVG });
    await settle();
    const more = () => el.querySelector<HTMLElement>('[data-ctl="copies:more"]');
    more()?.focus();
    more()?.click();
    await settle();
    expect(last()?.copies).toBe(2);
    expect(document.activeElement).toBe(more());
  });

  it("cuts in as few colours as asked, and says which went with which", async () => {
    const { st, el } = await open();
    st.set({ source: source(), svg: SVG });
    await settle();
    const at = (id: string) => el.querySelector<HTMLButtonElement>(`[data-ctl="${id}"]`);
    expect(at("colours:more")?.disabled).toBe(true);
    at("colours:less")?.click();
    await settle();
    expect(last().maxColours).toBe(1);
    expect(el.querySelector(".fabink .with .sw")?.getAttribute("title")).toBe(inks[0]);
    expect(at(`up:${inks[1]}`)).toBeNull();
    // All of them again is no limit, so that a colour switched on later is not joined.
    at("colours:more")?.click();
    await settle();
    expect(last().maxColours).toBe(0);
  });

  it("gives every control a name to be read aloud", async () => {
    const { st, el } = await open();
    st.set({ groupsOpen: { ...st.state.groupsOpen, fabFine: true, fabFiles: true } });
    st.set({ source: source(), svg: SVG });
    await settle();
    const nameless = [...el.querySelectorAll(".fabrail input, .fabrail select, .fabrail button")].filter(
      (e) => !e.getAttribute("aria-label") && !e.closest("label") && !(e instanceof HTMLButtonElement && e.textContent?.trim()),
    );
    expect(nameless.map((e) => e.outerHTML)).toEqual([]);
    expect(el.querySelector('[data-ctl="n:bleedMm"]')?.getAttribute("aria-label")).toBe("Each colour reaches … under those above.");
  });

  it("changes a stack's order from the top down, as it is listed", async () => {
    const { st, el } = await open();
    st.set({ source: source(), svg: SVG });
    await settle();
    const listed = () => [...el.querySelectorAll(".fabink > .num:not(.muted)")].map((x) => x.textContent);
    expect(listed()).toEqual(["#0000ff", "#ff0000"]);
    el.querySelector<HTMLElement>('[data-ctl="up:#ff0000"]')?.click();
    await settle();
    expect(listed()).toEqual(["#ff0000", "#0000ff"]);
    expect(last()?.order).toEqual(["#0000ff", "#ff0000"]);
  });
});
