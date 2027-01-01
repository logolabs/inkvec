/**
 * What the finished piece is shown on. White vinyl on a white ground is an empty picture, so
 * the ground is chosen from what the piece is made of, until someone says what it goes on.
 */

/** Grounds to choose from: paper, kraft, denim and a dark shirt. */
export const SURFACES: { hex: string; label: string }[] = [
  { hex: "#ffffff", label: "White" },
  { hex: "#c8ab82", label: "Kraft" },
  { hex: "#3f5f86", label: "Denim" },
  { hex: "#1d1c1b", label: "Black" },
];

/** WCAG relative luminance of `#rrggbb`. */
export function luminance(hex: string): number {
  const [r, g, b] = [1, 3, 5].map((i) => {
    const v = parseInt(hex.slice(i, i + 2), 16) / 255;
    return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

/** WCAG contrast ratio of two colours, 1 to 21. */
export function contrast(a: string, b: string): number {
  const [x, y] = [luminance(a), luminance(b)];
  return (Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05);
}

/** The ground whose contrast with the hardest to see of `inks` is largest. */
export function bestSurface(inks: string[]): string {
  const worst = (ground: string) => Math.min(...inks.map((ink) => contrast(ground, ink)));
  return SURFACES.map((s) => s.hex).reduce((best, hex) => (worst(hex) > worst(best) ? hex : best));
}
