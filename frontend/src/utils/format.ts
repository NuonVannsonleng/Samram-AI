import type { Severity } from "../types/api";

export const SEVERITY_COLORS: Record<Severity, string> = {
  clean: "#16a34a", // green
  moderate: "#ea580c", // orange
  dirty: "#dc2626", // red
};

export const SEVERITY_LABELS: Record<Severity, string> = {
  clean: "Clean",
  moderate: "Moderate",
  dirty: "Dirty",
};

export function severityColor(s: Severity | null | undefined): string {
  return s ? SEVERITY_COLORS[s] : "#64748b";
}

export function fmtPercent(v: number | null | undefined, digits = 1): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return `${v.toFixed(digits)}%`;
}

export function fmtNumber(v: number | string | null | undefined, digits = 3): string {
  if (v === null || v === undefined || v === "") return "—";
  if (typeof v === "string") return v;
  if (Number.isInteger(v)) return v.toLocaleString("en-US");
  return Number(v.toFixed(digits)).toString();
}

export function fmtDate(iso: string): string {
  const d = new Date(iso);
  return Number.isNaN(d.getTime())
    ? iso
    : d.toLocaleString(undefined, { year: "numeric", month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}

export function fmtCoord(v: number): string {
  return v.toFixed(5);
}

/** Share of the image covered by one mask, in percent. */
export function maskShare(area: number | null, width: number | null, height: number | null): number | null {
  if (area === null || !width || !height) return null;
  return (area / (width * height)) * 100;
}

/** "plastic_bottle" -> "Plastic bottle" when no class entry is available. */
export function humanize(key: string): string {
  const s = key.replace(/_/g, " ");
  return s.charAt(0).toUpperCase() + s.slice(1);
}

/** Validate a counting line typed as "x1,y1,x2,y2" (0..1). Returns the numbers or an error message. */
export function parseLine(text: string): number[] | string {
  const parts = text.split(",").map((s) => s.trim());
  if (parts.length !== 4) return "Enter four numbers: x1,y1,x2,y2";
  const v = parts.map(Number);
  if (v.some((n) => Number.isNaN(n) || n < 0 || n > 1)) return "Each number must be between 0 and 1";
  if (v[0] === v[2] && v[1] === v[3]) return "The two points must differ";
  return v;
}
