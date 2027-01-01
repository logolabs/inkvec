/**
 * The Fabricate tab's controls, in the order a maker decides: what is being made, how big and
 * how many, in which colours. What is rarely touched is folded under those, and the verdict and
 * Save stay in view below.
 */

import { fill, h, icon } from "../../lib/dom";
import type { FabCheck, FabOptions, FabPlan, FileUnits } from "../../lib/ipc";
import { copyText, revealAction, saveFiles, WEB } from "../../lib/platform";
import { count, duration, percent, type State, type Store } from "../../lib/state";
import { toast } from "../../components/overlays";
import { findings, remedy, verdict } from "./findings";
import { changedFrom, KINDS, kindOf, MATS, matOf, MODES, settingsOf, sheetPerColour, type Kind } from "./kinds";
import { hasDrawnProblems } from "./stage";
import { distance, inUnit, len, MM_PER_IN, size2 } from "./units";

type Fab = State["fab"];

export interface RailActions {
  change: (patch: Partial<FabOptions>) => void;
  openSvg: () => void;
  useTrace: () => void;
}

/** How the saved files state their size, and which programs read each correctly. */
const FILE_UNITS: [FileUnits, string, string][] = [
  ["mm", "Millimetres", "Exact by the SVG standard, and read correctly by most programs. If yours imports at the wrong size, choose the pixel rate it uses."],
  ["px96", "96 px/in", "For programs that read a bare pixel size at 96 to the inch: Inkscape, LightBurn, Carbide Create, Fusion."],
  ["px72", "72 px/in", "For Cricut Design Space and Silhouette Studio, which read a bare pixel size at 72 to the inch."],
];

/** Draws the rail into `el` from the store; its scrolling part outlives every drawing. */
export class Rail {
  readonly el = h("aside.minifyrail.fabrail");
  private scroll = h("div.railscroll");
  private foot = h("div.railfoot");

  constructor(
    private store: Store,
    private act: RailActions,
  ) {
    this.el.append(this.scroll, this.foot);
  }

  render(): void {
    const f = this.store.state.fab;
    this.el.hidden = !f.svg;
    if (!f.svg) return;
    // The rail is rebuilt under the keyboard: whoever was on a control stays on it.
    const on = this.el.contains(document.activeElement) ? document.activeElement?.getAttribute("data-ctl") : null;
    fill(
      this.scroll,
      this.source(f),
      f.error ? h("div.card", null, h("span.eyebrow", null, "This file could not be prepared"), h("span.faint", null, f.error)) : null,
      this.making(f),
      this.size(f),
      this.colours(f),
      this.fold("fabFine", "Fine-tuning", () => this.fine(f)),
      this.fold("fabFiles", "Files", () => this.files(f)),
    );
    fill(this.foot, this.footer(f));
    if (on) this.el.querySelector<HTMLElement>(`[data-ctl="${CSS.escape(on)}"]`)?.focus({ preventScroll: true });
  }

  private touch(): void {
    this.store.touch("fab");
  }

  // ------------------------------------------------------------- the parts ---

  private source(f: Fab): HTMLElement {
    const traced = Boolean(this.store.state.svg);
    return h(
      "div.fabsource",
      null,
      icon("file", 14),
      h("span.dim", null, f.name ?? "drawing"),
      f.fromTrace
        ? h("span.muted", { title: "Trace again and the sheets follow" }, "your trace")
        : traced
          ? h("button.btn.ghost.compact", { onclick: this.act.useTrace, title: "Use what the Vectorize tab traced" }, "Use my trace")
          : null,
      h("button.btn.ghost.compact", { onclick: this.act.openSvg }, "Open…"),
    );
  }

  /** What is being made, how its colours become sheets, and the one or two numbers it needs. */
  private making(f: Fab): HTMLElement {
    const o = f.options;
    const kind = kindOf(f.preset, o.mode);
    const inks = o.include.length;
    const moved = changedFrom(kind, o);
    const choose = (k: Kind, mode?: FabOptions["mode"]) => {
      f.preset = k.id;
      f.dxf = k.dxf;
      this.act.change({ ...settingsOf(k, inks), ...(mode ? { mode } : {}) });
    };
    return h(
      "div.card",
      null,
      h(
        "div.cardhead",
        null,
        h("span.eyebrow", null, "What are you making?"),
        moved ? h("button.reset", { onclick: () => choose(kind, o.mode), title: `Back to what ${kind.label.toLowerCase()} starts with` }, `Reset ${moved} changed`) : null,
      ),
      h(
        "div.kinds",
        { role: "group", "aria-label": "What are you making?" },
        ...KINDS.map((k) =>
          h(
            "button",
            { "aria-pressed": String(k.id === kind.id), "data-ctl": `kind:${k.id}`, onclick: () => k.id !== kind.id && choose(k) },
            icon(k.glyph, 17),
            h("b", null, k.label),
            h("span.muted", null, k.on),
          ),
        ),
      ),
      h("span.muted.note", null, kind.note),
      kind.modes.length > 1 && inks > 1
        ? h(
            "div.seg.even",
            { role: "group", "aria-label": "How the colours become sheets" },
            ...kind.modes.map((m) => h("button", { "aria-pressed": String(o.mode === m), "data-ctl": `mode:${m}`, title: MODES[m]?.note, onclick: () => this.act.change({ mode: m }) }, MODES[m]?.label ?? m)),
          )
        : null,
      o.mode === "stencil" && inks > 1
        ? h(
            "div.seg.even",
            { role: "group", "aria-label": "How many stencils" },
            ...([true, false] as const).map((each) =>
              h("button", { "aria-pressed": String(o.stencilPerColour === each), "data-ctl": `each:${each}`, onclick: () => this.act.change({ stencilPerColour: each }) }, each ? "One per colour" : "One for all"),
            ),
          )
        : null,
      ...this.numbers(f, kind),
    );
  }

  /** The numbers that make this kind what it is. */
  private numbers(f: Fab, kind: Kind): (HTMLElement | null)[] {
    const o = f.options;
    return [
      o.mode === "layered" ? this.say("Each colour reaches ", this.length("bleedMm"), " under those above.") : null,
      o.mode === "sticker" ? this.say("The cut is ", this.length("stickerMarginMm"), " outside the artwork.") : null,
      o.mode === "stencil" ? this.say("Bridges are ", this.length("bridgeMm", true), " wide, in a ", this.length("stencilMarginMm"), " frame.") : null,
      o.mode === "lines" ? this.say("The tip draws ", this.length("penMm", true), " wide.") : null,
      kind.id === "laser" ? this.say("The cut burns away ", this.length("kerfMm"), " (kerf). Parts are grown to make up for it.") : null,
    ];
  }

  private size(f: Fab): HTMLElement {
    const o = f.options;
    const plan = f.plan;
    const ratio = plan && plan.designMm[0] > 0 ? plan.designMm[1] / plan.designMm[0] : (f.analysis?.aspect ?? 1);
    const mat = matOf(o.matMm);
    const room = plan?.largestMm ?? null;
    const fills = room !== null && Math.abs(room - o.widthMm) < 0.1;
    return h(
      "div.card",
      null,
      h(
        "div.cardhead",
        null,
        h("span.eyebrow", null, "Size"),
        h(
          "div.seg",
          { role: "group", "aria-label": "Units" },
          ...(["mm", "in"] as const).map((unit) =>
            h(
              "button",
              {
                "aria-pressed": String(f.unit === unit),
                "data-ctl": `unit:${unit}`,
                onclick: () => {
                  f.unit = unit;
                  this.touch();
                },
              },
              unit,
            ),
          ),
        ),
      ),
      h(
        "div.fabsize",
        null,
        h("label", null, h("span.muted", null, "Width"), this.field("width", o.widthMm, (mm) => mm > 0 && this.act.change({ widthMm: mm }))),
        h("span.muted", { "aria-hidden": "true" }, "×"),
        h("label", null, h("span.muted", null, "Height"), this.field("height", o.widthMm * ratio, (mm) => mm > 0 && this.act.change({ widthMm: mm / ratio }))),
        // Not a label: a click on one presses the first button in it.
        h(
          "div",
          null,
          h("span.muted", null, "Copies"),
          this.stepper("copies", "Copies", "copy", o.copies, 500, (copies) => this.act.change({ copies })),
        ),
      ),
      h(
        "div.fabmat",
        null,
        h(
          "select",
          {
            "aria-label": "Mat or material",
            "data-ctl": "mat",
            onchange: (e: Event) => {
              const id = (e.target as HTMLSelectElement).value;
              const found = MATS.find((m) => m.id === id);
              f.ownMat = id === "own";
              this.act.change({ matMm: id === "any" ? null : (found?.mm ?? o.matMm ?? [300, 300]) });
            },
          },
          option("any", "On any size of material", !o.matMm),
          ...MATS.map((m) => option(m.id, m.label, !f.ownMat && m.id === mat?.id)),
          option("own", "My own size…", Boolean(o.matMm) && (f.ownMat || !mat)),
        ),
        room !== null && !fills
          ? h("button.btn.compact", { "data-ctl": "fill", title: `As large as ${o.copies > 1 ? `${o.copies} copies` : "it"} can be there: ${len(f.unit, room)} wide`, onclick: () => this.act.change({ widthMm: Math.floor(room * 10) / 10 }) }, "Fill it")
          : null,
      ),
      o.matMm && (f.ownMat || !mat)
        ? this.say(
            "It is ",
            this.field("matw", o.matMm[0], (mm) => mm > 0 && this.act.change({ matMm: [mm, o.matMm?.[1] ?? mm] })),
            " by ",
            this.field("math", o.matMm[1], (mm) => mm > 0 && this.act.change({ matMm: [o.matMm?.[0] ?? mm, mm] })),
            ".",
          )
        : null,
    );
  }

  private colours(f: Fab): HTMLElement | null {
    const a = f.analysis;
    if (!a) return null;
    const o = f.options;
    const stacked = o.mode === "layered" && o.include.length > 1;
    const apart = sheetPerColour(o) && o.include.length > 1;
    /** What each joined colour is cut with. */
    const joined = new Map(apart ? f.plan?.joined : []);
    const on = o.order.filter((x) => o.include.includes(x) && !joined.has(x));
    // Stacked, the list is the stack as it is seen, top sheet at the top; otherwise it is the
    // drawing's own order.
    const listed = stacked ? [...[...on].reverse(), ...a.colours.map((c) => c.hex).filter((x) => !on.includes(x))] : a.colours.map((c) => c.hex);
    const move = (hex: string, by: number) => {
      const [i, order] = [on.indexOf(hex), [...on]];
      [order[i], order[i + by]] = [order[i + by], order[i]];
      this.act.change({ order: [...order, ...joined.keys()] });
    };
    return h(
      "div.card",
      null,
      h("div.cardhead", null, h("span.eyebrow", null, stacked ? "Colours, top sheet first" : "Colours"), h("span.muted.num", null, `${o.include.length} of ${a.colours.length}`)),
      apart
        ? h(
            "div.fabmost",
            { title: "Those that matter least are cut with the colour most like them" },
            h("span", null, o.mode === "lines" ? "Pens" : "Colours to cut in"),
            this.stepper("colours", "Colours to cut in", "colour", Math.min(o.maxColours || Infinity, o.include.length), o.include.length, (n) => this.act.change({ maxColours: n < o.include.length ? n : 0 })),
          )
        : null,
      h(
        "div.fabinks",
        null,
        ...listed.map((hex) => {
          const c = a.colours.find((x) => x.hex === hex);
          if (!c) return null;
          const cut = o.include.includes(hex);
          const at = on.indexOf(hex);
          const notes = [c.background ? "page" : null, c.gradient ? "gradient" : null, c.translucent ? "see-through" : null].filter(Boolean);
          return h(
            "div.fabink",
            { class: cut ? undefined : "off" },
            h("button.switch", {
              role: "switch",
              "aria-checked": String(cut),
              "aria-label": `Cut ${hex}`,
              "data-ctl": `cut:${hex}`,
              onclick: () =>
                this.act.change({
                  include: cut ? o.include.filter((x) => x !== hex) : [...o.include, hex],
                  order: cut ? o.order : [...o.order.filter((x) => x !== hex), hex],
                }),
            }),
            h("span.sw", { style: { background: hex } }),
            h("span.num", null, hex, notes.length ? h("span.muted", null, ` ${notes.join(", ")}`) : null),
            joined.has(hex) ? h("span.with.muted", null, "cut with", h("span.sw", { title: joined.get(hex), style: { background: joined.get(hex) } })) : null,
            h("span.muted.num", null, percent(c.coverage, 1)),
            stacked && on.includes(hex)
              ? h(
                  "span.moves",
                  null,
                  h("button", { "aria-label": `${hex} higher in the stack`, title: "Higher in the stack", "data-ctl": `up:${hex}`, disabled: at === on.length - 1, onclick: () => move(hex, 1) }, icon("chevronUp", 14)),
                  h("button", { "aria-label": `${hex} lower in the stack`, title: "Lower in the stack", "data-ctl": `down:${hex}`, disabled: at === 0, onclick: () => move(hex, -1) }, icon("chevronDown", 14)),
                )
              : null,
          );
        }),
      ),
    );
  }

  /** A part of the rail that opens and stays as it was left. */
  private fold(id: string, label: string, body: () => (HTMLElement | null)[]): HTMLElement {
    const st = this.store.state;
    const open = st.groupsOpen[id] === true;
    return h(
      "section.card.fabfold",
      null,
      h(
        "button.groupbtn",
        {
          "aria-expanded": String(open),
          "data-ctl": `fold:${id}`,
          onclick: () => {
            st.groupsOpen[id] = !open;
            this.store.touch("groupsOpen");
            this.touch();
          },
        },
        icon(open ? "chevronDown" : "chevronRight", 13),
        h("span.eyebrow", null, label),
      ),
      open ? h("div.groupbody", null, ...body()) : null,
    );
  }

  private fine(f: Fab): (HTMLElement | null)[] {
    const o = f.options;
    const change = this.act.change;
    const lines = o.mode === "lines";
    const sheets = (f.plan?.layers.length ?? 0) > 1;
    return [
      lines
        ? this.say("Lines up to ", this.length("maxLineMm"), " wide are drawn once (0 for any width). Wider parts are drawn round their edge.")
        : this.say("Parts narrower than ", this.length("minFeatureMm", true), " are too thin to hold."),
      lines ? null : this.switch("thin", "Remove the thin parts", o.removeThin, () => change({ removeThin: !o.removeThin })),
      !lines && sheets ? this.switch("marks", "Crosses to line the sheets up", o.registration, () => change({ registration: !o.registration })) : null,
      o.mode === "sticker" || o.mode === "stencil" || lines ? null : this.switch("mirror", "Mirror", o.mirror, () => change({ mirror: !o.mirror }), "For iron-on, which is cut from the back."),
      lines ? null : this.say("A weeding border ", this.length("weedBorderMm"), " outside (0 for none)."),
      lines
        ? null
        : this.say("A router bit ", this.field("bit", 2 * o.dogboneMm, (mm) => change({ dogboneMm: mm / 2 })), " across (0 for none) gets dogbones at inside corners, so parts seat square."),
      this.say("Cuts stay within ", this.length("toleranceMm", true), " of the drawing."),
      this.switch(
        "square",
        "A square to measure",
        o.sizeCheckMm > 0,
        () => change({ sizeCheckMm: o.sizeCheckMm > 0 ? 0 : f.unit === "in" ? MM_PER_IN : 20 }),
        "Cut below the design. If it does not measure right, the program changed the size on import.",
      ),
    ];
  }

  private files(f: Fab): (HTMLElement | null)[] {
    const o = f.options;
    const change = this.act.change;
    const perMin = f.unit === "in" ? "in/min" : "mm/min";
    const per = f.unit === "in" ? MM_PER_IN : 1;
    return [
      h("span.dim", null, "Cut lines as"),
      h(
        "div.seg.even",
        { role: "group", "aria-label": "Cut lines as" },
        h("button", { "aria-pressed": String(o.cutStyle === "filled"), "data-ctl": "style:filled", onclick: () => change({ cutStyle: "filled" }) }, "Filled shapes"),
        h("button", { "aria-pressed": String(o.cutStyle === "hairline"), "data-ctl": "style:hairline", onclick: () => change({ cutStyle: "hairline" }) }, "Hairlines"),
      ),
      h("span.muted.note", null, o.cutStyle === "filled" ? "For Design Space and Silhouette Studio, which cut around every shape." : "For lasers and sign cutters, where only a hairline is a cut."),
      h("span.dim", null, "Sizes written in"),
      h(
        "div.seg.even",
        { role: "group", "aria-label": "Sizes written in" },
        ...FILE_UNITS.map(([id, label]) => h("button", { "aria-pressed": String(o.fileUnits === id), "data-ctl": `units:${id}`, onclick: () => change({ fileUnits: id }) }, label)),
      ),
      h("span.muted.note", null, FILE_UNITS.find((x) => x[0] === o.fileUnits)?.[2] ?? ""),
      this.switch(
        "dxf",
        "Also a DXF",
        f.dxf,
        () => {
          f.dxf = !f.dxf;
          this.touch();
        },
        "Every sheet as a layer, in millimetres with true arcs, for CAD and CNC programs.",
      ),
      this.switch(
        "gcode",
        "Also G-code, one file per sheet",
        f.gcode,
        () => {
          f.gcode = !f.gcode;
          this.touch();
        },
        "For GRBL lasers and plotters: holes first, origin at the lower left. Laser mode ($32=1) keeps the beam off between cuts.",
      ),
      f.gcode
        ? this.say(
            "Cut at ",
            this.number("feed", Number((o.gcodeFeedMmMin / per).toFixed(1)), (n) => n > 0 && change({ gcodeFeedMmMin: n * per })),
            ` ${perMin}, power S`,
            this.number("power", o.gcodePower, (n) => change({ gcodePower: n })),
            ", ",
            this.number("passes", o.gcodePasses, (n) => n >= 1 && change({ gcodePasses: Math.round(n) })),
            o.gcodePasses === 1 ? " pass." : " passes.",
          )
        : null,
    ];
  }

  // ------------------------------------------------------------ the footer ---

  private footer(f: Fab): (HTMLElement | null)[] {
    const plan = f.plan;
    if (!plan) return [this.saveRow(f)];
    const found = findings(plan.checks);
    const says = verdict(found);
    const sum = (of: (l: FabPlan["layers"][number]) => number) => plan.layers.reduce((a, l) => a + of(l), 0);
    const cut = sum((l) => l.cutMm);
    const pieces = sum((l) => l.parts);
    const time = f.gcode ? `, about ${duration((cut / f.options.gcodeFeedMmMin) * 60)}` : "";
    return [
      f.showChecks && found.length
        ? h(
            "div.fabfound",
            { id: "fabfound" },
            ...found.map((x) => {
              const fix = remedy(x, plan, f.unit);
              return h(
                "div.finding",
                { class: x.level },
                icon(x.level === "info" ? "info" : "alert", 14),
                h(
                  "div",
                  null,
                  h("b", null, x.title),
                  x.checks[0].why ? h("span.faint", null, inUnit(f.unit, x.checks[0].why)) : null,
                  ...x.checks.map((c) => this.where(f, plan, c)),
                ),
                fix ? h("button.btn.compact", { onclick: () => this.act.change(fix.patch) }, fix.label) : null,
              );
            }),
          )
        : null,
      h(
        "button.verdict",
        {
          class: says.level,
          "data-ctl": "verdict",
          disabled: !found.length,
          "aria-expanded": found.length ? String(f.showChecks) : null,
          "aria-controls": found.length ? "fabfound" : null,
          onclick: () => {
            f.showChecks = !f.showChecks;
            // Opening the list is asking where: show it, on the stage too.
            if (f.showChecks && hasDrawnProblems(plan)) f.showProblems = true;
            this.touch();
          },
        },
        icon(says.level === "info" ? "check" : "alert", 15),
        h("b", null, says.text),
        found.length ? icon(f.showChecks ? "chevronDown" : "chevronUp", 14) : null,
      ),
      h(
        "div.note.num",
        null,
        h("span", null, `${count(plan.layers.length)} ${f.options.mode === "lines" ? "pen" : "sheet"}${plan.layers.length === 1 ? "" : "s"}, ${count(pieces)} ${f.options.mode === "lines" ? "line" : "piece"}${pieces === 1 ? "" : "s"}`),
        h("span", { title: "All the cuts end to end" }, `${distance(f.unit, cut)} of cuts${time}`),
        h("span", { title: "Everything on the sheet: copies, crosses and borders" }, size2(f.unit, plan.sizeMm)),
      ),
      this.saveRow(f),
    ];
  }

  /** One check of a finding: which sheet or colour, and how much. */
  private where(f: Fab, plan: FabPlan, c: FabCheck): HTMLElement {
    const i = plan.layers.findIndex((l) => l.name === c.sheet);
    const text = inUnit(f.unit, c.message);
    if (i < 0 || plan.layers.length < 2) return h("span.faint", null, text);
    return h(
      "button.onsheet",
      {
        title: "Show it on its sheet",
        onclick: () => {
          f.view = i;
          f.showProblems = true;
          this.touch();
        },
      },
      h("span.sw", { style: { background: plan.layers[i].hex } }),
      h("span", null, `Sheet ${i + 1}`),
      h("span.faint", null, text),
    );
  }

  private saveRow(f: Fab): HTMLElement {
    const plan = f.plan;
    const none = !plan || plan.layers.length === 0;
    const many = (plan?.layers.length ?? 0) > 1;
    const word = f.options.mode === "lines" ? "pen drawing" : "sheet";
    const what = many ? `${plan?.layers.length} ${word}s` : `the ${word}`;
    return h(
      "div.row",
      null,
      h("button.btn.primary", { style: { flex: "1" }, "data-ctl": "save", disabled: none, onclick: () => plan && void save(f, plan, what) }, icon("download", 14), `${WEB ? "Download" : "Save"} ${what}${WEB ? "" : "…"}`),
      h(
        "button.btn",
        {
          "data-ctl": "copy",
          disabled: none,
          title: typeof f.view === "number" ? "Copies the sheet shown" : "Copies every sheet, in one file",
          onclick: async () => {
            if (!plan) return;
            await copyText(typeof f.view === "number" ? plan.layers[f.view].svg : plan.combinedSvg);
            toast("Copied. Paste it into Design Space, Silhouette Studio or LightBurn.");
          },
        },
        icon("copy", 14),
        "Copy",
      ),
    );
  }

  // ---------------------------------------------------------- small pieces ---

  /** A sentence with its numbers in it. Read aloud, each number is named by the whole of it. */
  private say(...parts: (string | HTMLElement)[]): HTMLElement {
    const el = h("span.sentence", null, ...parts);
    const words = parts.map((p) => (typeof p === "string" ? p : "…")).join("").trim();
    for (const input of el.querySelectorAll("input")) input.setAttribute("aria-label", words);
    return el;
  }

  private number(id: string, value: number, apply: (n: number) => void): HTMLInputElement {
    return h("input.inlinefield", {
      type: "text",
      inputmode: "decimal",
      value: String(value),
      "data-ctl": `n:${id}`,
      // Once the focus has moved on, so that the rail rebuilt for it keeps the next control.
      onchange: (e: Event) => {
        const text = (e.target as HTMLInputElement).value.replace(",", ".");
        const n = text.trim() === "" ? Number.NaN : Number(text);
        setTimeout(() => (Number.isFinite(n) && n >= 0 && n !== value ? apply(n) : this.touch()));
      },
    }) as HTMLInputElement;
  }

  /** A whole number from 1 to `most`, typed or stepped; `one` is one of what it counts. */
  private stepper(id: string, label: string, one: string, value: number, most: number, apply: (n: number) => void): HTMLElement {
    const step = (by: -1 | 1, word: string, glyph: string) =>
      h("button", { "aria-label": `One ${one} ${word}`, "data-ctl": `${id}:${by < 0 ? "less" : "more"}`, disabled: value + by < 1 || value + by > most, onclick: () => apply(value + by) }, icon(glyph, 12));
    const typed = this.number(id, value, (n) => n >= 1 && apply(Math.min(most, Math.round(n))));
    typed.setAttribute("aria-label", label);
    return h("span.stepper", null, step(-1, "fewer", "minus"), typed, step(1, "more", "plus"));
  }

  /** A length in the chosen unit, with the unit after it; applies millimetres. */
  private field(id: string, mm: number, apply: (mm: number) => void): HTMLElement {
    const inches = this.store.state.fab.unit === "in";
    const shown = Number(inches ? (mm / MM_PER_IN).toFixed(3) : mm.toFixed(2));
    return h("span.withunit", null, this.number(id, shown, (n) => apply(inches ? n * MM_PER_IN : n)), h("i", null, inches ? "in" : "mm"));
  }

  /** The length option `key`; `some` when nothing at all makes no sense for it. */
  private length(key: LengthKey, some = false): HTMLElement {
    return this.field(key, this.store.state.fab.options[key], (mm) => (some && mm <= 0 ? this.touch() : this.act.change({ [key]: mm })));
  }

  private switch(id: string, label: string, on: boolean, flip: () => void, note?: string): HTMLElement {
    return h(
      "div.fabswitch",
      null,
      h("span.dim", null, label),
      h("button.switch", { role: "switch", "aria-checked": String(on), "aria-label": label, "data-ctl": `s:${id}`, onclick: flip }),
      note ? h("span.muted.note", null, note) : null,
    );
  }
}

type LengthKey = "bleedMm" | "stickerMarginMm" | "bridgeMm" | "stencilMarginMm" | "penMm" | "kerfMm" | "maxLineMm" | "minFeatureMm" | "weedBorderMm" | "toleranceMm";

function option(value: string, label: string, selected: boolean): HTMLElement {
  return h("option", { value, selected }, label);
}

/** Every file of the job: to a folder on the desktop, as one download in a browser. */
async function save(f: Fab, plan: FabPlan, what: string): Promise<void> {
  const stem = (f.name ?? "drawing").replace(/\.svg$/i, "");
  const many = plan.layers.length > 1;
  const name = (i: number) => (many ? `${stem}-${i + 1}-${plan.layers[i].name.replace(/[^A-Za-z0-9_-]+/g, "")}` : `${stem}-cut`);
  const files = plan.layers.map((l, i) => ({ name: `${name(i)}.svg`, data: l.svg }));
  // Every sheet as a group of one file, which cutter software turns into layers on import:
  // often the only file anyone needs.
  if (many) files.push({ name: `${stem}-all.svg`, data: plan.combinedSvg });
  if (f.dxf) files.push({ name: `${stem}.dxf`, data: plan.dxf });
  if (f.gcode) files.push(...plan.layers.map((l, i) => ({ name: `${name(i)}.gcode`, data: l.gcode })));
  const saved = await saveFiles(files, `${stem}-sheets.zip`, "Choose a folder for the sheets");
  if (!saved) return;
  const all = `${what}${many ? " and one file with all of them" : ""}`;
  toast(saved.folder ? `Saved ${all} to ${saved.folder}` : `Downloaded ${all}${files.length > 1 ? ", as one .zip" : ""}`, { kind: "good", action: revealAction(saved.first) });
}
