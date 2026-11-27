import { Link } from "react-router-dom";
import { mediaUrl } from "../services/api";
import type { ReportSummary } from "../types/api";
import { fmtDate, fmtPercent } from "../utils/format";
import { SeverityBadge } from "./ui";

export default function ReportCard({ report }: { report: ReportSummary }) {
  return (
    <Link to={`/reports/${report.id}`} className="flex gap-3 rounded-lg border border-slate-200 p-2 hover:border-brand-300 hover:bg-brand-50/40">
      {report.thumbnail_url ? (
        <img src={mediaUrl(report.thumbnail_url)} alt="" className="h-16 w-20 shrink-0 rounded object-cover" loading="lazy" />
      ) : (
        <div className="h-16 w-20 shrink-0 rounded bg-slate-100" />
      )}
      <div className="min-w-0 text-sm">
        <div className="flex items-center gap-2">
          <span className="font-medium text-slate-800">#{report.id} {report.media_type === "video" ? "Video" : "Photo"}</span>
          {report.media_type === "image" ? <SeverityBadge level={report.litter_score} /> : <span className="text-xs text-slate-500">{report.status}</span>}
        </div>
        <div className="text-slate-600">
          {report.item_count ?? 0} item(s){report.coverage_percent !== null && ` · ${fmtPercent(report.coverage_percent)}`}
        </div>
        <div className="text-xs text-slate-500">{fmtDate(report.created_at)}{report.latitude !== null && " · located"}</div>
      </div>
    </Link>
  );
}
