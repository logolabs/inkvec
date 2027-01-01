/**
 * Zoom and pan for a picture drawn in one SVG: the wheel zooms about the pointer, a drag
 * pans, a double click shows all of it again. The picture is rebuilt at every change of the
 * job, so the camera outlives it and is put back on the next one.
 */

type Box = [number, number, number, number];

/** Closest zoom: one unit (a millimetre) is then about as wide as a thumb. */
const MAX_ZOOM = 40;

export class Camera {
  /** What the view is of; a different picture starts from the whole of it. */
  private key = "";
  private whole: Box = [0, 0, 1, 1];
  private box: Box = [0, 0, 1, 1];

  /** Look at `el`, whose whole extent is `whole`, from where `key` was last looked at from. */
  attach(el: SVGSVGElement, key: string, whole: Box): void {
    if (key !== this.key || whole.some((v, i) => v !== this.whole[i])) this.box = [...whole];
    this.key = key;
    this.whole = whole;
    this.apply(el);
    el.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        this.zoom(el, Math.exp(e.deltaY * (e.ctrlKey ? 0.01 : 0.0015)), e.clientX, e.clientY);
      },
      { passive: false },
    );
    el.addEventListener("dblclick", () => {
      this.box = [...this.whole];
      this.apply(el);
    });
    drag(el, (dx, dy) => {
      const k = el.getScreenCTM()?.a ?? 1;
      this.move(-dx / k, -dy / k);
      this.apply(el);
    });
  }

  /** Scale what is seen by `by` about a point of the screen. */
  private zoom(el: SVGSVGElement, by: number, x: number, y: number): void {
    const m = el.getScreenCTM();
    if (!m) return;
    const at = new DOMPoint(x, y).matrixTransform(m.inverse());
    const k = Math.min(1, Math.max(1 / MAX_ZOOM, (this.box[2] * by) / this.whole[2])) * (this.whole[2] / this.box[2]);
    this.box = [at.x - (at.x - this.box[0]) * k, at.y - (at.y - this.box[1]) * k, this.box[2] * k, this.box[3] * k];
    this.move(0, 0);
    this.apply(el);
  }

  /** Pan, never past the edge of the whole. */
  private move(dx: number, dy: number): void {
    const [x, y, w, h] = this.whole;
    this.box[0] = Math.min(x + w - this.box[2], Math.max(x, this.box[0] + dx));
    this.box[1] = Math.min(y + h - this.box[3], Math.max(y, this.box[1] + dy));
  }

  private apply(el: SVGSVGElement): void {
    el.setAttribute("viewBox", this.box.join(" "));
  }
}

/** Call `moved` with each step of a drag on `el`, in screen pixels. */
export function drag(el: HTMLElement | SVGElement, moved: (dx: number, dy: number) => void): void {
  el.addEventListener("pointerdown", (down) => {
    const e = down as PointerEvent;
    if (e.button !== 0) return;
    let [x, y] = [e.clientX, e.clientY];
    el.setPointerCapture(e.pointerId);
    const step = (ev: Event) => {
      const p = ev as PointerEvent;
      moved(p.clientX - x, p.clientY - y);
      [x, y] = [p.clientX, p.clientY];
    };
    el.addEventListener("pointermove", step);
    const end = () => el.removeEventListener("pointermove", step);
    el.addEventListener("pointerup", end, { once: true });
    el.addEventListener("pointercancel", end, { once: true });
  });
}
