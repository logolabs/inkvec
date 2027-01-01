/**
 * The Fabricate stage: the finished piece at its real size on what it goes on, its sheets
 * pulled apart, or one sheet as it lies on the mat with every cut line drawn.
 *
 * Every document of a plan is in millimetres and shares one frame, whose origin is the first
 * copy's upper left corner. So everything here is placed by its own `viewBox` in one SVG, and
 * the overlay of problems, the mat and the measurements need no arithmetic to line up.
 */

import { fill, h, icon, s } from "../../lib/dom";
import type { FabLayer, FabPlan } from "../../lib/ipc";
import type { State, Store } from "../../lib/state";
import { art, drawable } from "../minify";
import { Camera, drag } from "./camera";
import { bestSurface, luminance, SURFACES } from "./surface";
import { len, MM_PER_IN, size2, type Unit } from "./units";

type Fab = State["fab"];
type Box = [number, number, number, number];

/** Room on the stage around a picture, in screen pixels: for the measurements and some air. */
const MARGIN_PX = 62;
/** Most squares of the mat's grid across it; past that the next larger square is used. */
const MAX_SQUARES = 32;
const GRID_MM: Record<Unit, number[]> = {
  mm: [10, 50, 100, 500, 1000],
  in: [1, 6, 12, 60].map((n) => n * MM_PER_IN),
};

/** How the pulled-apart stack is turned when it opens, in degrees. */
const OPENS = { tilt: 56, spin: -34 };

/** The codes the overlay of problems draws something for. */
const DRAWN = new Set(["thin", "gaps", "specks", "bitTooBig"]);

/** Whether the plan has anything to draw in the overlay of problems. */
export function hasDrawnProblems(plan: FabPlan | null): boolean {
  return Boolean(plan?.checks.some((c) => DRAWN.has(c.code)));
}

/** Whether the sheets lie on each other in the finished piece, so pulling them apart says something. */
export function stacks(f: Fab): boolean {
  return (f.plan?.layers.length ?? 0) > 1 && (f.options.mode === "layered" || f.options.mode === "inlay");
}

/** What the piece is shown on: the colour chosen, or the one it is seen best on. */
export function surfaceOf(f: Fab): string {
  if (f.surface) return f.surface;
  const inks = f.options.mode === "sticker" ? ["#ffffff"] : (f.plan?.layers ?? []).map((l) => l.hex);
  const drawn = inks.length ? inks : f.options.include;
  return bestSurface(drawn.length ? drawn : ["#000000"]);
}

/** `svg` as an element at its own place in the plan's frame, with that place. */
function placed(svg: string, cls: string): { el: SVGSVGElement; box: Box } | null {
  const el = drawable(svg);
  if (!el) return null;
  const box = (el.getAttribute("viewBox") ?? "0 0 1 1").split(/[\s,]+/).map(Number) as Box;
  for (const [k, v] of Object.entries({ x: box[0], y: box[1], width: box[2], height: box[3], class: cls })) el.setAttribute(k, String(v));
  return { el, box };
}

/** A sheet as a small picture, its cut lines drawn to be seen. */
function cutArt(l: FabLayer): HTMLElement {
  const el = h("span.cutart", null, art(l.svg));
  el.style.setProperty("--sheet", l.hex);
  return el;
}

/** `box` with `pad` more on every side. */
function grown([x, y, w, hh]: Box, pad: number): Box {
  return [x - pad, y - pad, w + 2 * pad, hh + 2 * pad];
}

/** Draws the stage into `tools`, `pane` and `strip` from the store. */
export class Stage {
  readonly tools = h("div.viewertools");
  readonly pane = h("div.pane.fabpane");
  readonly strip = h("div.sheetstrip", { role: "group", "aria-label": "What to look at" });
  readonly el = h("main.stage", null, this.tools, h("div.panes", null, this.pane), this.strip);
  private camera = new Camera();
  /** How the pulled-apart stack is turned, in degrees, kept between drawings. */
  private turn = { ...OPENS };
  /** Whether the stack was already apart at the last drawing: it opens once, not at every change. */
  private wasApart = false;

  constructor(private store: Store) {}

  render(): void {
    const f = this.store.state.fab;
    const plan = f.plan;
    this.tools.hidden = this.strip.hidden = !plan;
    if (!plan) {
      this.pane.style.background = "";
      this.wasApart = false;
      fill(this.pane, f.svg && !f.error ? h("span.faint", null, "Preparing the sheets…") : f.svg ? art(f.svg) : null);
      return;
    }
    if (f.view === "apart" && !stacks(f)) f.view = "finished";
    if (typeof f.view === "number" && f.view >= plan.layers.length) f.view = "finished";
    this.drawTools(f, plan);
    this.drawStrip(f, plan);
    this.pane.style.background = f.view === "finished" ? surfaceOf(f) : "";
    fill(this.pane, f.view === "finished" ? this.finished(f, plan) : f.view === "apart" ? this.apart(plan) : this.onMat(f, plan, f.view));
    this.wasApart = f.view === "apart";
  }

  private show(view: Fab["view"]): void {
    this.store.state.fab.view = view;
    this.store.touch("fab");
  }

  private drawTools(f: Fab, plan: FabPlan): void {
    const sheet = typeof f.view === "number" ? plan.layers[f.view] : null;
    fill(
      this.tools,
      h("span.eyebrow", null, sheet ? `Sheet ${(f.view as number) + 1} of ${plan.layers.length}` : f.view === "apart" ? "The sheets, pulled apart" : "The finished piece"),
      h("span.muted.num", null, sheet ? `${sheet.name}, ${size2(f.unit, sheet.materialMm)} of material` : f.view === "apart" ? "Drag to turn it" : size2(f.unit, plan.designMm)),
      h("span.spacer"),
      f.view === "finished" ? this.surfaces(f) : null,
      hasDrawnProblems(plan) && f.view !== "apart"
        ? h(
            "button.toggle.problems",
            {
              "aria-pressed": String(f.showProblems),
              title: "Parts that are too thin in red, gaps that are too narrow in amber, loose specks ringed",
              onclick: () => {
                f.showProblems = !f.showProblems;
                this.store.touch("fab");
              },
            },
            icon("alert", 12),
            "Problems",
          )
        : null,
    );
  }

  /** What it goes on: a few common colours and any other. */
  private surfaces(f: Fab): HTMLElement {
    const now = surfaceOf(f);
    const pick = (hex: string) => {
      f.surface = hex;
      this.store.touch("fab");
    };
    return h(
      "div.surfaces",
      { role: "group", "aria-label": "What it goes on" },
      h("span.muted", null, "On"),
      ...SURFACES.map((x) =>
        h("button", { "aria-pressed": String(now === x.hex), "aria-label": x.label, title: x.label, style: { background: x.hex }, onclick: () => pick(x.hex) }),
      ),
      h("input", { type: "color", value: now, title: "Any other colour", "aria-label": "Any other colour", onchange: (e: Event) => pick((e.target as HTMLInputElement).value) }),
    );
  }

  /** What there is to look at, as small pictures. */
  private drawStrip(f: Fab, plan: FabPlan): void {
    const item = (view: Fab["view"], picture: Node, label: string, note: string, ground?: string) =>
      h(
        "button",
        { "aria-pressed": String(f.view === view), onclick: () => this.show(view) },
        h("span.thumb", { style: { background: ground ?? "" } }, picture),
        h("span.words", null, h("b", null, label), h("span.muted.num", null, note)),
      );
    const pieces = (l: FabLayer) => `${l.parts} ${f.options.mode === "lines" ? "line" : "piece"}${l.parts === 1 ? "" : "s"}`;
    fill(
      this.strip,
      item("finished", art(plan.previewSvg), "Finished", len(f.unit, plan.designMm[0]), surfaceOf(f)),
      stacks(f) ? item("apart", icon("layers", 24), "Apart", `${plan.layers.length} sheets`) : null,
      ...plan.layers.map((l, i) => item(i, cutArt(l), plan.layers.length > 1 ? `${i + 1}. ${l.name}` : l.name, pieces(l), "var(--mat)")),
    );
  }

  /** One SVG of the whole extent `whole`, with a margin for what is written beside it. */
  private picture(key: string, whole: Box, draw: (px: number) => (Node | null)[]): SVGElement {
    const room = [Math.max(120, this.pane.clientWidth - 2 * MARGIN_PX), Math.max(120, this.pane.clientHeight - 2 * MARGIN_PX)];
    // Millimetres to a screen pixel, when the whole of it is in view.
    const px = Math.max(whole[2] / room[0], whole[3] / room[1]);
    const el = s("svg.board", { width: "100%", height: "100%", role: "img", "aria-label": key }, ...draw(px)) as SVGSVGElement;
    this.camera.attach(el, key, grown(whole, MARGIN_PX * px));
    return el;
  }

  /** The overlay `svg` of problems, when they are to be shown. */
  private problems(f: Fab, svg: string): SVGSVGElement | null {
    return f.showProblems ? (placed(svg, "problems")?.el ?? null) : null;
  }

  private finished(f: Fab, plan: FabPlan): Node | null {
    const piece = placed(plan.previewSvg, "");
    if (!piece) return null;
    const ink = luminance(surfaceOf(f)) > 0.18 ? "#1a1816" : "#faf8f5";
    // A pen's drawing is what the pen leaves, over a ghost of the drawing it came from.
    const pen = f.options.mode === "lines" ? placed(plan.combinedSvg, "") : null;
    if (pen) piece.el.setAttribute("opacity", "0.16");
    return this.picture("The finished piece", piece.box, (px) => [piece.el, pen?.el ?? null, this.problems(f, plan.problemsSvg), measures(plan.designMm, piece.box, f.unit, ink, px)]);
  }

  /** Sheet `i` on the mat, or on a grid when no mat was chosen. */
  private onMat(f: Fab, plan: FabPlan, i: number): Node | null {
    const sheet = placed(plan.layers[i].svg, "cutart");
    if (!sheet) return null;
    sheet.el.style.setProperty("--sheet", plan.layers[i].hex);
    const [x, y, w, hh] = sheet.box;
    const longest = Math.max(...(plan.matMm ?? plan.sizeMm));
    const step = GRID_MM[f.unit].find((g) => longest / g <= MAX_SQUARES) ?? longest;
    const snug = (v: number) => (Math.ceil(v / step) + 1) * step;
    const [mw, mh] = plan.matMm ?? [snug(w), snug(hh)];
    const mat: Box = [x + (w - mw) / 2, y + (hh - mh) / 2, mw, mh];
    const whole: Box = [Math.min(x, mat[0]), Math.min(y, mat[1]), Math.max(w, mw), Math.max(hh, mh)];
    const says = `1 square = ${f.unit === "in" ? `${Math.round(step / MM_PER_IN)} in` : `${step} mm`}`;
    return this.picture(`Sheet ${i + 1}`, whole, (px) => [
      ...matGrid(mat, step, px),
      sheet.el,
      this.problems(f, plan.layers[i].problemsSvg),
      s("text.matnote", { x: mat[0] + mat[2], y: mat[1] + mat[3] + 18 * px, "font-size": 11 * px, "text-anchor": "end" }, `${plan.matMm ? `${size2(f.unit, plan.matMm)}, ` : ""}${says}`),
    ]);
  }

  /** The sheets one above the other, in the order they go on. */
  private apart(plan: FabPlan): HTMLElement {
    const n = plan.layers.length;
    const [w, hh] = plan.sizeMm;
    // As large as the pane holds at the angle it opens at: a square sheet turned half way is
    // √2 sides wide, and as tall as that leaned back, over the height of the pile.
    const lean = (OPENS.tilt * Math.PI) / 180;
    const [across, down] = [this.pane.clientWidth, this.pane.clientHeight].map((v) => 0.86 * v);
    const gap = Math.min(120, (0.5 * down) / (n * Math.sin(lean)));
    const side = Math.max(140, Math.min(across / Math.SQRT2, (down - (n - 1) * gap * Math.sin(lean)) / (Math.SQRT2 * Math.cos(lean))));
    const k = side / Math.max(w, hh);
    const stack = h(
      "div.stack",
      { style: { width: `${w * k}px`, height: `${hh * k}px` } },
      ...plan.layers.map((l, i) => {
        const slab = h("div.slab.cutart", null, h("span.num", null, `${i + 1}`), drawable(l.svg));
        slab.style.setProperty("--at", String(i - (n - 1) / 2));
        slab.style.setProperty("--sheet", l.hex);
        return slab;
      }),
    );
    /** Turned by hand; the size stays what it was at the angle it opened at. */
    const pose = () => {
      const tilt = (this.turn.tilt * Math.PI) / 180;
      stack.style.setProperty("--flat", Math.cos(tilt).toFixed(4));
      stack.style.setProperty("--rise", `${(gap * Math.sin(tilt)).toFixed(2)}px`);
      stack.style.setProperty("--spin", `${this.turn.spin}deg`);
    };
    pose();
    // It opens from the finished pile the first time it is looked at.
    if (!this.wasApart) stack.classList.add("opening");
    const el = h("div.apart", null, stack);
    drag(el, (dx, dy) => {
      this.turn.spin += dx * 0.4;
      this.turn.tilt = Math.min(85, Math.max(0, this.turn.tilt - dy * 0.3));
      pose();
    });
    return el;
  }
}

/** A cutting mat with its grid, counted from its upper left corner. */
function matGrid([x, y, w, hh]: Box, step: number, px: number): SVGElement[] {
  const line = `M${step} 0H0V${step}`;
  return [
    s("defs", null, s("pattern", { id: "matgrid", x, y, width: step, height: step, patternUnits: "userSpaceOnUse" }, s("path", { d: line, "stroke-width": px }))),
    s("rect.mat", { x, y, width: w, height: hh, rx: 6 * px, "stroke-width": px }),
    s("rect", { x, y, width: w, height: hh, rx: 6 * px, fill: "url(#matgrid)" }),
  ];
}

/**
 * The first copy's width above the piece and its height to the left of it, as on a drawing for
 * a workshop. `box` is all of the piece, which a sticker's paper makes larger than its artwork.
 */
function measures([w, hh]: [number, number], [left, top]: Box, unit: Unit, ink: string, px: number): SVGElement {
  const [x, y, tick, size] = [left - 14 * px, top - 14 * px, 4 * px, 11.5 * px];
  const label = (at: [number, number], text: string, turn: string | null = null) =>
    s("text", { x: at[0], y: at[1], "font-size": size, "text-anchor": "middle", transform: turn }, text);
  const side = x - 7 * px;
  return s(
    "g.measures",
    { stroke: ink, fill: ink, "stroke-width": px },
    s("path", {
      fill: "none",
      d: `M0 ${y}H${w}M0 ${y - tick}v${2 * tick}M${w} ${y - tick}v${2 * tick}M${x} 0V${hh}M${x - tick} 0h${2 * tick}M${x - tick} ${hh}h${2 * tick}`,
    }),
    label([w / 2, y - 7 * px], len(unit, w)),
    label([side, hh / 2], len(unit, hh), `rotate(-90 ${side} ${hh / 2})`),
  );
}
