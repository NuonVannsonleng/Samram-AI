import { Fragment, useState } from "react";
import { useClasses } from "../hooks/useApi";
import type { Detection } from "../types/api";
import { fmtPercent, maskShare } from "../utils/format";
import { ClassChip } from "./ui";

const RECYCLE_STYLE: Record<string, string> = {
  usually: "bg-green-100 text-green-800",
  sometimes: "bg-amber-100 text-amber-800",
  rarely: "bg-orange-100 text-orange-800",
  no: "bg-slate-200 text-slate-700",
};

interface Props {
  detections: Detection[];
  width: number | null;
  height: number | null;
  selected?: number | null;
  onSelect?: (id: number | null) => void;
  video?: boolean;
}

export default function DetectionTable({ detections, width, height, selected = null, onSelect, video = false }: Props) {
  const { byKey, disclaimer } = useClasses();
  const [open, setOpen] = useState<number | null>(null);

  if (!detections.length) {
    return <p className="text-sm text-slate-500">No litter was detected at the current confidence threshold.</p>;
  }
  return (
    <div>
      <div className="overflow-x-auto">
        <table className="w-full text-left text-sm">
          <thead className="border-b border-slate-200 text-xs uppercase tracking-wide text-slate-500">
            <tr>
              <th className="py-2 pr-3">{video ? "Track" : "#"}</th>
              <th className="py-2 pr-3">Class</th>
              <th className="py-2 pr-3">Confidence</th>
              <th className="py-2 pr-3">{video ? "Frames seen" : "Mask area"}</th>
              <th className="py-2 pr-3">Recycling</th>
            </tr>
          </thead>
          <tbody>
            {detections.map((d, i) => {
              const share = maskShare(d.mask_area, width, height);
              return (
                <Fragment key={d.id}>
                  <tr
                    className={`cursor-pointer border-b border-slate-100 ${selected === d.id ? "bg-brand-50" : "hover:bg-slate-50"}`}
                    onMouseEnter={() => onSelect?.(d.id)}
                    onMouseLeave={() => onSelect?.(null)}
                    onClick={() => setOpen(open === d.id ? null : d.id)}
                  >
                    <td className="py-2 pr-3 font-mono text-slate-500">{video ? `#${d.tracking_id}` : i + 1}</td>
                    <td className="py-2 pr-3">
                      <ClassChip name={byKey[d.class_name]?.name ?? d.display_name} color={byKey[d.class_name]?.color} />
                    </td>
                    <td className="py-2 pr-3">
                      <div className="flex items-center gap-2">
                        <div className="h-1.5 w-16 rounded bg-slate-200">
                          <div className="h-1.5 rounded bg-brand-500" style={{ width: `${d.confidence * 100}%` }} />
                        </div>
                        {d.confidence.toFixed(2)}
                      </div>
                    </td>
                    <td className="py-2 pr-3 text-slate-600">
                      {video ? d.frames_seen : d.mask_area !== null ? `${d.mask_area.toLocaleString()} px (${fmtPercent(share, 2)})` : "box only"}
                    </td>
                    <td className="py-2 pr-3">
                      <span className={`rounded-full px-2 py-0.5 text-xs font-medium ${RECYCLE_STYLE[d.recycling.recyclability] ?? "bg-slate-100"}`}>
                        {d.recycling.recyclability}
                      </span>
                      <span className="ml-2 text-xs text-brand-700">{open === d.id ? "hide" : "advice"}</span>
                    </td>
                  </tr>
                  {open === d.id && (
                    <tr className="border-b border-slate-100 bg-slate-50">
                      <td />
                      <td colSpan={4} className="py-3 pr-3 text-sm text-slate-700">
                        {d.recycling.recommendation}
                      </td>
                    </tr>
                  )}
                </Fragment>
              );
            })}
          </tbody>
        </table>
      </div>
      {disclaimer && <p className="mt-3 text-xs text-slate-500">{disclaimer}</p>}
    </div>
  );
}
