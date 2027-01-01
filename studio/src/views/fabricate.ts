/**
 * The Fabricate tab: turn a drawing into sheets a cutter can use.
 *
 * Vinyl in one colour or stacked in several, iron-on, print-then-cut stickers, stencils, pen
 * lines, parts for a laser. The engine (`inkvec-fab`) does the geometry in millimetres; this
 * tab asks what a person at a cutter decides (what it is, how big, how many, which colours)
 * and shows, before anything is cut, the finished piece, each sheet on its mat, and what will
 * go wrong and where.
 *
 * It takes what the Vectorize tab traced, and follows it when it is traced again, or any SVG.
 * A plan takes tens of milliseconds, so the sheets are rebuilt at every change. This file
 * holds the request and its answer; `fabricate/stage.ts` draws the answer and
 * `fabricate/rail.ts` the controls.
 */

import { h, icon } from "../lib/dom";
import { api, type FabOptions } from "../lib/ipc";
import { pickFiles, readPickedText, type Picked } from "../lib/platform";
import type { Store } from "../lib/state";
import { toast } from "../components/overlays";
import { kindOf } from "./fabricate/kinds";
import { Rail } from "./fabricate/rail";
import { Stage } from "./fabricate/stage";

/** How long a plan may take before the stage says that it is at work. */
const QUIET_MS = 250;

export function createFabricate(store: Store): HTMLElement {
  let asked = 0;
  /** Ask the engine for the sheets; an answer overtaken by a later request is dropped. */
  const run = async () => {
    const f = store.state.fab;
    if (!f.svg) return;
    const mine = ++asked;
    const slow = setTimeout(() => stage.el.classList.add("busy"), QUIET_MS);
    try {
      const plan = await api.fabPrepare(f.svg, f.options);
      if (mine !== asked) return;
      f.plan = plan;
      f.error = null;
    } catch (e) {
      if (mine !== asked) return;
      f.plan = null;
      f.error = String(e);
    } finally {
      clearTimeout(slow);
      if (mine === asked) stage.el.classList.remove("busy");
    }
    store.touch("fab");
  };

  /** Take a drawing: see what is in it, choose its colours, and build the sheets. */
  const take = async (name: string, svg: string, fromTrace: boolean) => {
    const f = store.state.fab;
    const again = f.fromTrace && fromTrace && f.name === name;
    Object.assign(f, { name, svg, fromTrace, error: null });
    if (!again) Object.assign(f, { plan: null, view: "finished" });
    try {
      const a = await api.fabAnalyze(svg);
      if (f.svg !== svg) return;
      f.analysis = a;
      const inks = a.colours.filter((c) => !c.background).map((c) => c.hex);
      // The same drawing traced again keeps what was chosen for it, where that is still there.
      const kept = again && f.options.include.length > 0 && f.options.include.every((x) => inks.includes(x));
      if (!kept) {
        f.options.include = inks;
        // Largest at the bottom: how a traced logo's colours stack in nearly every case.
        f.options.order = [...inks];
        f.options.maxColours = 0;
        const kind = kindOf(f.preset, f.options.mode);
        // More than one colour is almost always meant to be cut as more than one.
        if (inks.length > 1 && f.options.mode === "singleColour") f.options.mode = kind.modes[0];
      }
    } catch (e) {
      f.analysis = null;
      f.plan = null;
      f.error = String(e);
      store.touch("fab");
      return;
    }
    store.touch("fab");
    await run();
  };

  const openPicked = async (picked: Picked) => {
    try {
      await take(picked.name, await readPickedText(picked), false);
    } catch (e) {
      toast(String(e), { kind: "bad" });
    }
  };
  const openSvg = async () => {
    const [picked] = await pickFiles([{ name: "SVG", extensions: ["svg"] }]);
    if (picked) await openPicked(picked);
  };
  const useTrace = () => {
    const { svg, source } = store.state;
    if (svg) void take(source?.name ? `${source.name.replace(/\.[^.]+$/, "")}.svg` : "trace.svg", svg, true);
  };
  /** While the drawing is the trace, or there is none yet, the tab shows what was last traced. */
  const follow = () => {
    const { svg, tab, fab } = store.state;
    if (tab === "fabricate" && svg && fab.svg !== svg && (fab.fromTrace || !fab.svg)) useTrace();
  };
  const change = (patch: Partial<FabOptions>) => {
    Object.assign(store.state.fab.options, patch);
    store.touch("fab");
    void run();
  };

  const stage = new Stage(store);
  const rail = new Rail(store, { change, openSvg, useTrace });
  const start = startScreen(openSvg, () => store.set({ tab: "vectorize" }));
  const el = h("div.fabricate", null, start, stage.el, rail.el) as HTMLElement & { acceptDropped?: (p: Picked) => Promise<boolean> };
  el.acceptDropped = async (picked) => {
    if (!picked.name.toLowerCase().endsWith(".svg")) return false;
    await openPicked(picked);
    return true;
  };

  const render = () => {
    start.hidden = Boolean(store.state.fab.svg);
    stage.el.hidden = !start.hidden;
    rail.render();
    stage.render();
  };
  store.on(["fab"], render);
  store.on(["svg", "tab"], follow);
  // The stage is measured to draw its dimensions at a readable size.
  new ResizeObserver(() => store.state.fab.plan && stage.render()).observe(stage.pane);
  render();
  follow();
  return el;
}

/** Nothing open yet: what the tab is for, and the two ways in. */
function startScreen(openSvg: () => void, trace: () => void): HTMLElement {
  return h(
    "main.firstrun.fabstart",
    null,
    h(
      "div.welcome",
      null,
      h("h2", null, "From a drawing to the real thing"),
      h("p", null, "Vinyl, iron-on, stickers, stencils, pen and laser: real sizes, one sheet for each colour, and what would go wrong shown before you cut."),
    ),
    h(
      "div.openers",
      null,
      h(
        "div.drop",
        null,
        h("span.glyph", null, icon("layers", 30)),
        h("span.headline.resting", null, "Drop an SVG here"),
        h("span.headline.release", null, "Let go to open it"),
        h("div.row", null, h("button.btn.primary", { onclick: openSvg }, "Open an SVG"), h("button.btn", { onclick: trace }, "Trace a picture first")),
      ),
      h(
        "div.demo.fabdemo",
        { "aria-hidden": "true" },
        h("div.stack", null, ...DEMO.map((svg, i) => demoSlab(svg, i))),
      ),
    ),
  );
}

/** A badge in three sheets, bottom first, for the start screen. */
const DEMO = [
  '<circle cx="50" cy="50" r="42" fill="#24446b"/>',
  '<circle cx="50" cy="50" r="33" fill="#f3ead9"/>',
  '<path d="M50 24l7.6 16.6 18.1 2.1-13.4 12.4 3.6 17.9L50 64l-15.9 9 3.6-17.9-13.4-12.4 18.1-2.1z" fill="#c9754a"/>',
];

function demoSlab(body: string, i: number): HTMLElement {
  const slab = h("div.slab");
  slab.innerHTML = `<svg viewBox="0 0 100 100">${body}</svg>`;
  slab.style.setProperty("--at", String(i - 1));
  return slab;
}
