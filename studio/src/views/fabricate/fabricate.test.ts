import { describe, expect, it } from "vitest";

import type { FabCheck, FabPlan } from "../../lib/ipc";
import { defaultFabOptions } from "../../lib/state";
import { findings, remedy, verdict } from "./findings";
import { changedFrom, KINDS, kindOf, MATS, matOf, settingsOf } from "./kinds";
import { bestSurface, contrast } from "./surface";
import { distance, inUnit } from "./units";

const check = (level: FabCheck["level"], code: string, sheet: string | null = null): FabCheck => ({ level, code, sheet, message: "2 places", why: "" });
const plan = (largestMm: number | null) => ({ largestMm }) as FabPlan;

describe("what is being made", () => {
  it("starts where the engine's own defaults do", () => {
    const o = { ...defaultFabOptions(), include: ["#112233"] };
    expect(changedFrom(KINDS[0], o)).toBe(0);
  });

  it("gives every kind all the settings any kind has, so that none keeps what another set", () => {
    const keys = KINDS.map((k) => Object.keys(settingsOf(k, 3)).sort().join());
    expect(new Set(keys).size).toBe(1);
  });

  it("stacks several colours and makes one sheet of one", () => {
    const vinyl = kindOf("vinyl", "layered");
    expect(settingsOf(vinyl, 4).mode).toBe("layered");
    expect(settingsOf(vinyl, 1).mode).toBe("singleColour");
    expect(settingsOf(kindOf("sticker", "sticker"), 1).mode).toBe("sticker");
  });

  it("finds the kind from what is made when the one remembered cannot make it", () => {
    expect(kindOf(null, "stencil").id).toBe("stencil");
    expect(kindOf("htv", "layered").id).toBe("htv");
    expect(kindOf("htv", "lines").id).toBe("pen");
  });

  it("counts what was moved, and not the way colours become sheets", () => {
    const laser = kindOf("laser", "inlay");
    const o = { ...defaultFabOptions(), include: ["#000000", "#ffffff"], ...settingsOf(laser, 2) };
    expect(changedFrom(laser, { ...o, mode: "layered" })).toBe(0);
    expect(changedFrom(laser, { ...o, kerfMm: 0.2, mirror: true })).toBe(2);
  });

  it("knows a mat again by its size", () => {
    for (const m of MATS) expect(matOf([...m.mm])?.id).toBe(m.id);
    expect(matOf([123, 456])).toBeNull();
    expect(matOf(null)).toBeNull();
  });
});

describe("what the preflight found", () => {
  it("is one line for each kind of trouble, the most serious first", () => {
    const f = findings([check("info", "bridges"), check("warn", "thin", "a"), check("warn", "thin", "b"), check("error", "tooBig")]);
    expect(f.map((x) => x.code)).toEqual(["tooBig", "thin", "bridges"]);
    expect(f[1].checks.map((c) => c.sheet)).toEqual(["a", "b"]);
  });

  it("is ready when all there is to say is information", () => {
    expect(verdict(findings([])).text).toBe("Ready to cut");
    expect(verdict(findings([check("info", "sizeCheck")]))).toEqual({ level: "info", text: "Ready to cut" });
    expect(verdict(findings([check("warn", "thin"), check("warn", "gaps")])).text).toBe("2 things to look at first");
    expect(verdict(findings([check("warn", "thin"), check("error", "tooBig")]))).toEqual({ level: "error", text: "It does not fit" });
  });

  it("offers the change that ends it, where one does", () => {
    const [big] = findings([check("error", "tooBig")]);
    // 66.58 shown as 66.5: never rounded up to what does not fit.
    expect(remedy(big, plan(66.58), "mm")).toEqual({ label: "Make it 66.5 mm wide", patch: { widthMm: 66.5 } });
    expect(remedy(big, plan(null), "mm")).toBeNull();
    expect(remedy(findings([check("warn", "thin")])[0], plan(null), "mm")?.patch).toEqual({ removeThin: true });
    expect(remedy(findings([check("warn", "slivers")])[0], { ...plan(null), cuttable: 4 }, "mm")).toEqual({ label: "Cut in 4 colours", patch: { maxColours: 4 } });
    expect(remedy(findings([check("warn", "gaps")])[0], plan(null), "mm")).toBeNull();
  });
});

describe("what it is shown on", () => {
  it("is never a ground the piece disappears on", () => {
    for (const inks of [["#ffffff"], ["#000000"], ["#fdf6e3", "#eeeeee"], ["#1a1816", "#402010"]]) {
      const ground = bestSurface(inks);
      for (const ink of inks) expect(contrast(ground, ink)).toBeGreaterThan(3);
    }
  });
});

describe("lengths", () => {
  it("turns the engine's sentences to inches, areas included", () => {
    expect(inUnit("in", "2 places, 25.4 mm² in all")).toBe("2 places, 0.0394 in² in all");
    expect(inUnit("in", "Narrower than 0.8 mm: they may tear.")).toBe("Narrower than 0.031 in: they may tear.");
    expect(inUnit("mm", "0.8 mm")).toBe("0.8 mm");
  });
  it("says a long way in metres or feet", () => {
    expect(distance("mm", 255.4)).toBe("255 mm");
    expect(distance("mm", 3412)).toBe("3.4 m");
    expect(distance("in", 3048)).toBe("10.0 ft");
  });
});
