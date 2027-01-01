/**
 * The loupe: a round lens that follows the pointer over the viewer and shows the same spot
 * of both drawings, several times closer: the source's pixels on the left of the lens, the
 * vector on the right.
 *
 * At Fit the source and the vector look alike, which is the result working and also why
 * nobody can see what they gained. The lens answers that without a click: point at an edge
 * and its left half is steps, its right half a line. It reads the viewer's own pan and zoom,
 * so what is under the pointer is what the lens is centred on.
 *
 * It steps aside where it would say nothing or get in the way: for touch and pen (no hover),
 * while the view is being dragged, once the source's own pixels are already large on screen,
 * and for a drawing so big that redrawing it under a moving pointer would stutter.
 */

import { fill, h } from "../lib/dom";

/** The lens's diameter in screen pixels. Not from the literature: a third of a small pane. */
export const LENS = 208;
/** How much closer than the view the lens is. Not from the literature: judged by eye. */
const CLOSER = 6;
/** The lens shows a source pixel at least this large, so that it reads as a pixel. */
const MIN_PIXEL = 5;
/** Past this many screen pixels per source pixel the view itself shows the pixels. */
const VIEW_IS_CLOSE = 4;
/** The most elements the lens copies and repaints as the pointer moves. */
const MAX_ELEMENTS = 3000;

/** What the viewer tells the lens each time it may have moved. */
export interface LoupeView {
  /** The pane the pointer is over, and the pointer's place in it. */
  pane: HTMLElement;
  x: number;
  y: number;
  zoom: number;
  pan: { x: number; y: number };
  /** The drawing's own space (its viewBox), which the source is laid out in too. */
  box: { x: number; y: number; w: number; h: number };
}

/** How many times the drawing's size the lens shows at a view zoom of `zoom`. */
export function lensZoom(zoom: number): number {
  return Math.max(zoom * CLOSER, MIN_PIXEL);
}

/**
 * Where the drawing's corner goes inside the lens, so that the point under the pointer is at
 * the lens's middle. Coordinates are from the drawing's top left corner.
 */
export function lensOffset(v: Pick<LoupeView, "x" | "y" | "zoom" | "pan">): { x: number; y: number } {
  const k = lensZoom(v.zoom) / v.zoom;
  return { x: LENS / 2 - (v.x - v.pan.x) * k, y: LENS / 2 - (v.y - v.pan.y) * k };
}

/** The lens, as the viewer drives it. */
export interface Loupe {
  /** What it magnifies: the source's image address and the drawing on screen. */
  show(source: string | null, drawing: SVGSVGElement | null): void;
  move(view: LoupeView): void;
  hide(): void;
}

/** Build the lens inside `host` (the viewer's panes). */
export function createLoupe(host: HTMLElement): Loupe {
  const pixels = h("div.half.pixels");
  const vector = h("div.half.vector");
  const el = h("div.loupe", { "aria-hidden": "true" }, pixels, vector, h("i.seam"));
  el.hidden = true;
  host.append(el);

  let source: string | null = null;
  let drawing: SVGSVGElement | null = null;
  // The copies are made the first time the lens is needed for a drawing, not per trace.
  let img: HTMLImageElement | null = null;
  let copy: SVGSVGElement | null = null;
  let sized = Number.NaN;

  const copies = (): boolean => {
    if (!source || !drawing) return false;
    if (!copy) {
      if (drawing.getElementsByTagName("*").length > MAX_ELEMENTS) return false;
      img = h("img", { src: source, alt: "", draggable: "false" }) as HTMLImageElement;
      copy = drawing.cloneNode(true) as SVGSVGElement;
      copy.removeAttribute("style");
      fill(pixels, img);
      fill(vector, copy);
      sized = Number.NaN;
    }
    return true;
  };

  return {
    show(nextSource, nextDrawing) {
      source = nextSource;
      drawing = nextDrawing;
      img = null;
      copy = null;
      fill(pixels);
      fill(vector);
      el.hidden = true;
    },
    move(v) {
      if (v.zoom >= VIEW_IS_CLOSE || !copies() || !img || !copy) {
        el.hidden = true;
        return;
      }
      const z = lensZoom(v.zoom);
      if (z !== sized) {
        sized = z;
        for (const node of [img, copy]) {
          node.style.width = `${v.box.w * z}px`;
          node.style.height = `${v.box.h * z}px`;
        }
      }
      const at = lensOffset(v);
      for (const node of [img, copy]) {
        node.style.left = `${at.x}px`;
        node.style.top = `${at.y}px`;
      }
      const pane = v.pane.getBoundingClientRect();
      const inside = host.getBoundingClientRect();
      el.style.transform = `translate(${pane.left - inside.left + v.x - LENS / 2}px, ${pane.top - inside.top + v.y - LENS / 2}px)`;
      el.hidden = false;
    },
    hide() {
      el.hidden = true;
    },
  };
}
