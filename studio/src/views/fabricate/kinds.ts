/**
 * What can be made, and on what: the one choice the Fabricate tab opens with, and the mats
 * and sheets a job can be laid out on. Data and the questions asked of it, no interface.
 */

import type { FabMode, FabOptions } from "../../lib/ipc";
import { MM_PER_IN } from "./units";

export type KindId = "vinyl" | "htv" | "sticker" | "stencil" | "pen" | "laser";

/** One thing a maker sets out to make, and the settings that come with it. */
export interface Kind {
  id: KindId;
  label: string;
  glyph: string;
  /** What goes in the machine, in a few words. */
  on: string;
  note: string;
  /** How the colours can become sheets, the usual way first; empty when there is one way. */
  modes: FabMode[];
  /** Whether a DXF is usually wanted beside the SVG. */
  dxf: boolean;
  /** What differs from `COMMON`. */
  settings: Partial<FabOptions>;
}

/** The settings every kind starts from, so that none keeps what another one set. */
const COMMON: Partial<FabOptions> = {
  cutStyle: "filled",
  mirror: false,
  registration: true,
  bleedMm: 0.8,
  minFeatureMm: 0.8,
  stickerMarginMm: 3,
  bridgeMm: 1.5,
  stencilMarginMm: 10,
  stencilPerColour: true,
  penMm: 0.4,
  maxLineMm: 0,
  kerfMm: 0,
  dogboneMm: 0,
};

export const KINDS: Kind[] = [
  {
    id: "vinyl",
    label: "Vinyl decal",
    glyph: "layers",
    on: "Adhesive vinyl",
    note: "For Cricut, Silhouette and Brother cutters: filled shapes, with crosses to line the colours up.",
    modes: ["layered", "inlay", "singleColour"],
    dxf: false,
    settings: {},
  },
  {
    id: "htv",
    label: "Iron-on",
    glyph: "zap",
    on: "Heat-transfer vinyl",
    note: "Cut face down, so every sheet is mirrored. Glitter, holographic and puff go on top only.",
    modes: ["layered", "inlay", "singleColour"],
    dxf: false,
    settings: { mirror: true, bleedMm: 0.3, minFeatureMm: 1 },
  },
  {
    id: "sticker",
    label: "Sticker",
    glyph: "square",
    on: "Print, then cut",
    note: "Print the artwork, then the machine cuts the contour around it.",
    modes: ["sticker"],
    dxf: false,
    settings: {},
  },
  {
    id: "stencil",
    label: "Stencil",
    glyph: "droplet",
    on: "Mylar or card",
    note: "For paint or etching cream. Loose centres, like the middle of an O, are held by bridges.",
    modes: ["stencil"],
    dxf: false,
    settings: { minFeatureMm: 1.5 },
  },
  {
    id: "pen",
    label: "Pen or score",
    glyph: "pen",
    on: "Pen, foil, engraving",
    note: "Each line is drawn once, down its middle, instead of round both its edges.",
    modes: ["lines"],
    dxf: true,
    settings: {},
  },
  {
    id: "laser",
    label: "Laser or CNC",
    glyph: "crosshair",
    on: "Wood, acrylic, card",
    note: "Hairlines in LightBurn's layer colours, inner shapes cut first. Measure your own kerf: CO₂ lasers take 0.1–0.2 mm, diodes 0.15–0.3 mm.",
    modes: ["inlay", "layered", "singleColour"],
    dxf: true,
    settings: { cutStyle: "hairline", registration: false, kerfMm: 0.15, minFeatureMm: 0.3 },
  },
];

/** What each way of turning colours into sheets is called, and what it means. */
export const MODES: Partial<Record<FabMode, { label: string; note: string }>> = {
  layered: { label: "Stacked", note: "One sheet per colour, each reaching under the colours above it, so no gap can open." },
  inlay: { label: "Side by side", note: "One sheet per colour, cut exactly and laid edge to edge. Thinner, but unforgiving to line up." },
  singleColour: { label: "One colour", note: "Everything joined into one sheet of one material." },
};

/** The kind `id` names, or failing that the one that makes `mode`. */
export function kindOf(id: string | null, mode: FabMode): Kind {
  const named = KINDS.find((k) => k.id === id && k.modes.includes(mode));
  return named ?? KINDS.find((k) => k.modes.includes(mode)) ?? KINDS[0];
}

/** Whether every colour is cut from a material of its own. */
export function sheetPerColour(o: FabOptions): boolean {
  return o.mode === "stencil" ? o.stencilPerColour : o.mode !== "singleColour" && o.mode !== "sticker";
}

/** The settings of `kind` for a drawing of `inks` colours. */
export function settingsOf(kind: Kind, inks: number): Partial<FabOptions> {
  // With one colour there is nothing to stack or to lay beside it.
  const mode = inks < 2 && kind.modes.includes("singleColour") ? "singleColour" : kind.modes[0];
  return { ...COMMON, ...kind.settings, mode };
}

/** How many of `options` are no longer what `kind` starts with. */
export function changedFrom(kind: Kind, options: FabOptions): number {
  const start = settingsOf(kind, options.include.length);
  return (Object.keys(start) as (keyof FabOptions)[]).filter((k) => k !== "mode" && start[k] !== options[k]).length;
}

/** A mat, a sheet of material or a machine's bed. */
export interface Mat {
  id: string;
  label: string;
  mm: [number, number];
}

const inches = (w: number, h: number): [number, number] => [w * MM_PER_IN, h * MM_PER_IN];

/** The common ones. A Cricut cuts to within a quarter inch of its mat's edge. */
export const MATS: Mat[] = [
  { id: "cricut-12", label: "Cricut mat, 12 × 12 in", mm: inches(11.5, 11.5) },
  { id: "cricut-24", label: "Cricut mat, 12 × 24 in", mm: inches(11.5, 23.5) },
  { id: "sheet-12", label: "Sheet, 12 × 12 in", mm: inches(12, 12) },
  { id: "letter", label: "Letter, 8.5 × 11 in", mm: inches(8.5, 11) },
  { id: "a4", label: "A4, 210 × 297 mm", mm: [210, 297] },
  { id: "a3", label: "A3, 297 × 420 mm", mm: [297, 420] },
  { id: "bed-300", label: "Laser bed, 300 × 200 mm", mm: [300, 200] },
  { id: "bed-400", label: "Laser bed, 400 × 400 mm", mm: [400, 400] },
  { id: "bed-600", label: "Laser bed, 600 × 400 mm", mm: [600, 400] },
];

/** The mat of this size, if it is one of the common ones. */
export function matOf(mm: [number, number] | null): Mat | null {
  const same = (a: number, b: number) => Math.abs(a - b) < 0.05;
  return (mm && MATS.find((m) => same(m.mm[0], mm[0]) && same(m.mm[1], mm[1]))) ?? null;
}
