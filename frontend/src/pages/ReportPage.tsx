import { useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { ImageReportView, VideoReportView } from "../components/ReportViews";
import { Button, ErrorBox, PageHeader, Spinner } from "../components/ui";
import { useAsync, useInterval } from "../hooks/useApi";
import { api } from "../services/api";
import type { Report } from "../types/api";
import { fmtDate } from "../utils/format";

export default function ReportPage() {
  const id = Number(useParams().id);
  const nav = useNavigate();
  const r = useAsync(() => api.report(id), [id]);
  const [report, setReport] = useState<Report>();
  const [error, setError] = useState<string>();
  useEffect(() => setReport(r.data), [r.data]);
  useInterval(r.reload, 2000, report?.status === "queued" || report?.status === "processing");

  if (r.loading && !report) return <Spinner />;
  if (r.error) return <ErrorBox message={r.error} />;
  if (!report) return null;

  const remove = async () => {
    if (!window.confirm(`Delete report #${report.id} and its files? This cannot be undone.`)) return;
    try {
      await api.deleteReport(report.id);
      nav("/");
    } catch (e) {
      setError((e as Error).message);
    }
  };

  return (
    <div>
      <PageHeader
        title={`Report #${report.id} — ${report.media_type === "video" ? "video" : "photo"}`}
        subtitle={`${report.original_filename ?? ""} · ${fmtDate(report.created_at)}`}
        actions={
          <div className="flex gap-2">
            <Link to="/map" className="rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm text-slate-700 hover:bg-slate-50">Map</Link>
            <Button variant="danger" onClick={remove}>Delete</Button>
          </div>
        }
      />
      {error && <ErrorBox message={error} />}
      {report.media_type === "image" ? <ImageReportView report={report} onChange={setReport} /> : <VideoReportView report={report} />}
    </div>
  );
}
