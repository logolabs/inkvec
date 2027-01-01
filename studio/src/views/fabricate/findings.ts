/**
 * What the preflight found, as a person at the cutter reads it: one verdict, then one line
 * for each kind of trouble however many sheets have it, with the change that ends it where
 * there is one.
 */

import type { FabCheck, FabOptions, FabPlan } from "../../lib/ipc";
import { len, type Unit } from "./units";

/** Every check of one kind. */
export interface Finding {
  code: string;
  level: FabCheck["level"];
  title: string;
  checks: FabCheck[];
}

const TITLES: Record<string, string> = {
  tooBig: "It does not fit",
  empty: "Nothing to cut",
  thin: "Parts that are too thin",
  gaps: "Gaps that are too narrow",
  slivers: "Colours too small for a sheet",
  specks: "Pieces that are easily lost",
  bitTooBig: "Places the bit cannot enter",
  unsupported: "Left out of the cut",
  gradient: "Gradients become one colour",
  translucent: "See-through colours become solid",
  paths: "A great many pieces",
  nodes: "More detail than cutters like",
  bridges: "Loose centres held by bridges",
  dogbones: "Inside corners relieved",
  sizeCheck: "A square to measure",
  lines: "Lines drawn once",
};

const RANK = { error: 0, warn: 1, info: 2 } as const;

/** The checks grouped by kind, the most serious first. */
export function findings(checks: FabCheck[]): Finding[] {
  const out = new Map<string, Finding>();
  for (const c of checks) {
    const f = out.get(c.code) ?? { code: c.code, level: c.level, title: TITLES[c.code] ?? c.message, checks: [] };
    f.checks.push(c);
    if (RANK[c.level] < RANK[f.level]) f.level = c.level;
    out.set(c.code, f);
  }
  return [...out.values()].sort((a, b) => RANK[a.level] - RANK[b.level]);
}

/** The one line above Save. */
export function verdict(found: Finding[]): { level: FabCheck["level"]; text: string } {
  const error = found.find((f) => f.level === "error");
  if (error) return { level: "error", text: error.title };
  const warnings = found.filter((f) => f.level === "warn").length;
  if (warnings) return { level: "warn", text: `${warnings} thing${warnings === 1 ? "" : "s"} to look at first` };
  return { level: "info", text: "Ready to cut" };
}

/** The change that ends a finding, with what its button says; null when it takes judgement. */
export function remedy(f: Finding, plan: FabPlan, unit: Unit): { label: string; patch: Partial<FabOptions> } | null {
  if (f.code === "thin") return { label: "Remove them", patch: { removeThin: true } };
  if (f.code === "slivers" && plan.cuttable > 0) return { label: `Cut in ${plan.cuttable} colour${plan.cuttable === 1 ? "" : "s"}`, patch: { maxColours: plan.cuttable } };
  if (f.code === "tooBig" && plan.largestMm) {
    // Down to what is shown, so the number typed for it fits too.
    const widthMm = Math.floor(plan.largestMm * 10) / 10;
    return { label: `Make it ${len(unit, widthMm)} wide`, patch: { widthMm } };
  }
  return null;
}
