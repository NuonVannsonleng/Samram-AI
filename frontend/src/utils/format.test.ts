import { describe, expect, it } from "vitest";
import { fmtNumber, fmtPercent, humanize, maskShare, parseLine, severityColor } from "./format";

describe("format helpers", () => {
  it("formats percentages and missing values", () => {
    expect(fmtPercent(12.345)).toBe("12.3%");
    expect(fmtPercent(null)).toBe("—");
  });

  it("formats numbers", () => {
    expect(fmtNumber(1234)).toBe("1,234");
    expect(fmtNumber(0.41234)).toBe("0.412");
    expect(fmtNumber(null)).toBe("—");
    expect(fmtNumber("D1")).toBe("D1");
  });

  it("uses green / orange / red for severity", () => {
    expect(severityColor("clean")).toBe("#16a34a");
    expect(severityColor("moderate")).toBe("#ea580c");
    expect(severityColor("dirty")).toBe("#dc2626");
    expect(severityColor(null)).toBe("#64748b");
  });

  it("computes mask share of the image", () => {
    expect(maskShare(25, 10, 10)).toBe(25);
    expect(maskShare(null, 10, 10)).toBeNull();
  });

  it("humanizes class keys", () => {
    expect(humanize("plastic_bottle")).toBe("Plastic bottle");
  });

  it("validates counting lines", () => {
    expect(parseLine("0, 0.75, 1, 0.75")).toEqual([0, 0.75, 1, 0.75]);
    expect(parseLine("0,0.75,1")).toMatch(/four/);
    expect(parseLine("0,0.75,1.5,0.75")).toMatch(/between/);
    expect(parseLine("0.5,0.5,0.5,0.5")).toMatch(/differ/);
  });
});
