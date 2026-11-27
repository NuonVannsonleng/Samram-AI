import { useState } from "react";
import { useClasses } from "../hooks/useApi";
import { mediaUrl } from "../services/api";
import type { Report } from "../types/api";

type Mode = "interactive" | "annotated" | "compare";

interface Props {
  report: Report;
  selected: number | null;
  onSelect: (id: number | null) => void;
}

/** Original image with masks and boxes drawn as SVG (hover to highlight), the server-rendered
 *  annotated image, or both side by side. Polygon and box coordinates are image pixels. */
export default function AnnotatedViewer({ report, selected, onSelect }: Props) {
  const [mode, setMode] = useState<Mode>("interactive");
  const [showMasks, setShowMasks] = useState(true);
  const [showBoxes, setShowBoxes] = useState(true);
  const { byKey } = useClasses();
  const w = report.width ?? 1;
  const h = report.height ?? 1;
  const tab = (m: Mode, label: string) => (
    <button
      onClick={() => setMode(m)}
      className={`rounded-md px-3 py-1.5 text-sm font-medium ${mode === m ? "bg-brand-600 text-white" : "text-slate-600 hover:bg-slate-100"}`}
      aria-pressed={mode === m}
    >
      {label}
    </button>
  );

  return (
    <div>
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex gap-1 rounded-lg bg-slate-100 p-1">
          {tab("interactive", "Masks & boxes")}
          {tab("annotated", "Annotated")}
          {tab("compare", "Original vs annotated")}
        </div>
        {mode === "interactive" && (
          <div className="flex gap-4 text-sm text-slate-600">
            <label className="flex items-center gap-1.5">
              <input type="checkbox" checked={showMasks} onChange={(e) => setShowMasks(e.target.checked)} className="accent-brand-600" />
              Masks
            </label>
            <label className="flex items-center gap-1.5">
              <input type="checkbox" checked={showBoxes} onChange={(e) => setShowBoxes(e.target.checked)} className="accent-brand-600" />
              Boxes
            </label>
          </div>
        )}
      </div>

      {mode === "interactive" && (
        <div className="relative overflow-hidden rounded-lg bg-slate-900">
          <img src={mediaUrl(report.original_url)} alt="Analysed photo" className="block w-full" />
          <svg viewBox={`0 0 ${w} ${h}`} className="absolute inset-0 h-full w-full" preserveAspectRatio="none" onMouseLeave={() => onSelect(null)}>
            {report.detections.map((d, i) => {
              const color = byKey[d.class_name]?.color ?? "#94a3b8";
              const active = selected === d.id;
              const dim = selected !== null && !active;
              const sw = Math.max(w, h) / (active ? 250 : 400);
              return (
                <g key={d.id} onMouseEnter={() => onSelect(d.id)} style={{ cursor: "pointer", opacity: dim ? 0.35 : 1 }}>
                  {showMasks && d.polygon && (
                    <polygon points={d.polygon.map((p) => p.join(",")).join(" ")} fill={color} fillOpacity={active ? 0.6 : 0.4} stroke={color} strokeWidth={sw} />
                  )}
                  {showBoxes && (
                    <rect x={d.bbox.x} y={d.bbox.y} width={d.bbox.width} height={d.bbox.height} fill={showMasks && d.polygon ? "none" : `${color}22`} stroke={color} strokeWidth={sw} />
                  )}
                  {showBoxes && (
                    <text x={d.bbox.x + sw} y={Math.max(d.bbox.y - sw * 1.5, Math.max(w, h) / 45)} fontSize={Math.max(w, h) / 45} fill="#fff" stroke="#000" strokeWidth={sw / 2} paintOrder="stroke" fontWeight={600}>
                      {i + 1}
                    </text>
                  )}
                </g>
              );
            })}
          </svg>
        </div>
      )}
      {mode === "annotated" && <img src={mediaUrl(report.annotated_url)} alt="Annotated result" className="w-full rounded-lg" />}
      {mode === "compare" && (
        <div className="grid gap-3 md:grid-cols-2">
          <figure>
            <img src={mediaUrl(report.original_url)} alt="Original photo" className="w-full rounded-lg" />
            <figcaption className="mt-1 text-center text-xs text-slate-500">Original</figcaption>
          </figure>
          <figure>
            <img src={mediaUrl(report.annotated_url)} alt="Annotated result" className="w-full rounded-lg" />
            <figcaption className="mt-1 text-center text-xs text-slate-500">Annotated</figcaption>
          </figure>
        </div>
      )}
    </div>
  );
}
