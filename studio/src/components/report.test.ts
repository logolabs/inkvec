import { describe, expect, it } from "vitest";
import { verdict } from "./report";

describe("the verdict in words", () => {
  it("never says invisible on the average alone", () => {
    expect(verdict({ meanDe00: 0.1, worstDe00: 0.7 })).toBe("No visible difference");
    expect(verdict({ meanDe00: 0.1, worstDe00: 1.4 })).toBe("Differs only at a few edges");
  });
  it("says so when a difference can be seen", () => {
    expect(verdict({ meanDe00: 1.3, worstDe00: 6 })).toBe("Slightly different");
    expect(verdict({ meanDe00: 3, worstDe00: 9 })).toBe("Visibly different");
  });
  it("does not blame the drawing for a JPEG's damage", () => {
    expect(verdict({ meanDe00: 2.6, worstDe00: 9 }, true)).toBe("Differs, compression damage included");
    expect(verdict({ meanDe00: 0.4, worstDe00: 0.9 }, true)).toBe("No visible difference");
  });
  it("claims nothing without a measurement", () => {
    expect(verdict(null)).toBe("Not measured yet");
    expect(verdict({ meanDe00: null, worstDe00: null })).toBe("Not measured yet");
  });
});
