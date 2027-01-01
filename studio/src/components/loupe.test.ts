import { beforeEach, describe, expect, it } from "vitest";
import { createLoupe, LENS, lensOffset, lensZoom } from "./loupe";

const SVG = "http://www.w3.org/2000/svg";

/** A drawing of `n` paths. */
function drawing(n: number): SVGSVGElement {
  const el = document.createElementNS(SVG, "svg");
  for (let i = 0; i < n; i++) el.append(document.createElementNS(SVG, "path"));
  return el;
}

describe("the loupe's geometry", () => {
  it("puts the point under the pointer at the middle of the lens", () => {
    for (const zoom of [0.3, 1, 3]) {
      const view = { x: 250, y: 120, zoom, pan: { x: 40, y: -15 } };
      const at = lensOffset(view);
      const z = lensZoom(zoom);
      // The same drawing point, through the view and through the lens.
      const px = (view.x - view.pan.x) / zoom;
      const py = (view.y - view.pan.y) / zoom;
      expect(at.x + px * z).toBeCloseTo(LENS / 2, 6);
      expect(at.y + py * z).toBeCloseTo(LENS / 2, 6);
    }
  });

  it("is always closer than the view, and shows a pixel as at least five", () => {
    expect(lensZoom(0.25)).toBe(5);
    for (const zoom of [0.25, 0.5, 1, 2, 4]) expect(lensZoom(zoom)).toBeGreaterThan(zoom);
  });
});

describe("the loupe", () => {
  let host: HTMLElement;
  const view = (zoom: number) => ({ pane: host, x: 10, y: 10, zoom, pan: { x: 0, y: 0 }, box: { x: 0, y: 0, w: 64, h: 64 } });
  const lens = () => host.querySelector<HTMLElement>(".loupe")!;
  beforeEach(() => {
    host = document.createElement("div");
  });

  it("shows both drawings, and nothing until there are two", () => {
    const loupe = createLoupe(host);
    loupe.show("source.png", null);
    loupe.move(view(1));
    expect(lens().hidden).toBe(true);
    loupe.show("source.png", drawing(3));
    loupe.move(view(1));
    expect(lens().hidden).toBe(false);
    expect(lens().querySelector("img")!.getAttribute("src")).toBe("source.png");
    expect(lens().querySelectorAll("path")).toHaveLength(3);
    loupe.hide();
    expect(lens().hidden).toBe(true);
  });

  it("steps aside once the view shows the pixels, and for a drawing too big to repaint", () => {
    const loupe = createLoupe(host);
    loupe.show("source.png", drawing(3));
    loupe.move(view(12));
    expect(lens().hidden).toBe(true);
    loupe.show("source.png", drawing(4000));
    loupe.move(view(1));
    expect(lens().hidden).toBe(true);
  });
});
