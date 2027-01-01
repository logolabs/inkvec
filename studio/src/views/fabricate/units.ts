/**
 * Lengths as the Fabricate tab writes them. The engine works in millimetres; someone working
 * in inches reads and types inches, in its findings too.
 */

/** What lengths are shown in. */
export type Unit = "mm" | "in";

export const MM_PER_IN = 25.4;

/** A length, for reading. */
export function len(unit: Unit, mm: number, digits = 1): string {
  return unit === "in" ? `${(mm / MM_PER_IN).toFixed(digits + 1)} in` : `${mm.toFixed(digits)} mm`;
}

/** A width by a height, for reading. */
export function size2(unit: Unit, [w, h]: [number, number]): string {
  return unit === "in"
    ? `${(w / MM_PER_IN).toFixed(2)} × ${(h / MM_PER_IN).toFixed(2)} in`
    : `${w.toFixed(1)} × ${h.toFixed(1)} mm`;
}

/** A long way, such as all a sheet's cuts end to end. */
export function distance(unit: Unit, mm: number): string {
  if (unit === "in") return mm < 12 * MM_PER_IN ? len(unit, mm, 0) : `${(mm / MM_PER_IN / 12).toFixed(1)} ft`;
  return mm < 1000 ? `${Math.round(mm)} mm` : `${(mm / 1000).toFixed(1)} m`;
}

/** One of the engine's sentences in the chosen unit, areas included. */
export function inUnit(unit: Unit, message: string): string {
  if (unit !== "in") return message;
  return message
    .replace(/(\d+(?:\.\d+)?) mm²/g, (_m, n) => `${(Number(n) / (MM_PER_IN * MM_PER_IN)).toFixed(4)} in²`)
    .replace(/(\d+(?:\.\d+)?) mm(?![²\w])/g, (_m, n) => `${(Number(n) / MM_PER_IN).toFixed(3)} in`);
}
