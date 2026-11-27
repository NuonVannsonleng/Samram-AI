import { useState } from "react";
import { useAsync, useClasses } from "../hooks/useApi";
import { api, mediaUrl } from "../services/api";
import type { Report } from "../types/api";
import { fmtDate, fmtNumber, fmtPercent, humanize, SEVERITY_LABELS } from "../utils/format";
import AnnotatedViewer from "./AnnotatedViewer";
import DetectionTable from "./DetectionTable";
import LocationPanel from "./LocationPanel";
import { Card, ClassChip, Notice, SeverityBadge, Spinner, StatCard } from "./ui";

function SeverityExplanation({ report }: { report: Report }) {
  const cfg = useAsync(() => api.config(), []);
  const sev = report.details?.severity;
  if (!sev) return null;
  const c = cfg.data?.scoring;
  return (
    <div className="text-sm text-slate-600">
      <p>
        Coverage {fmtPercent(sev.coverage_percent, 2)} → <b>{SEVERITY_LABELS[sev.coverage_level]}</b>; {sev.count} item{sev.count === 1 ? "" : "s"} →{" "}
        <b>{SEVERITY_LABELS[sev.count_level]}</b>.{" "}
        {sev.rule === "max_of_two" ? "The overall level is the worse of the two." : `Rule: ${sev.rule}.`}
      </p>
      {c && (
        <p className="mt-1 text-xs text-slate-500">
          Thresholds: coverage moderate from {c.coverage_percent.moderate_from}%, dirty from {c.coverage_percent.dirty_from}%; items moderate from{" "}
          {c.object_count.moderate_from}, dirty from {c.object_count.dirty_from}. A heuristic for one photo, not a validated pollution index.
        </p>
      )}
    </div>
  );
}

export function ImageReportView({ report, onChange }: { report: Report; onChange: (r: Report) => void }) {
  const [selected, setSelected] = useState<number | null>(null);
  return (
    <div className="space-y-6">
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <StatCard label="Items detected" value={report.item_count ?? 0} hint={`confidence ≥ ${report.details?.conf_threshold ?? 0.25}`} />
        <StatCard
          label="Visible coverage"
          value={fmtPercent(report.coverage_percent, 2)}
          hint={report.coverage_method === "box" ? "from boxes (detector only; overestimates)" : "union of masks / image area"}
        />
        <StatCard label="Litter severity" value={<SeverityBadge level={report.litter_score} size="lg" />} />
        <StatCard label="Inference time" value={`${fmtNumber(report.inference_time, 0)} ms`} hint={report.model_version ?? undefined} />
      </div>
      <Card>
        <SeverityExplanation report={report} />
      </Card>
      <div className="grid gap-6 xl:grid-cols-5">
        <Card title="Result" className="xl:col-span-3">
          <AnnotatedViewer report={report} selected={selected} onSelect={setSelected} />
          <p className="mt-2 text-xs text-slate-500">
            {report.width} × {report.height} px analysed · {report.original_filename} · {fmtDate(report.created_at)}
          </p>
        </Card>
        <Card title={`Detections (${report.detections.length})`} className="xl:col-span-2">
          <DetectionTable detections={report.detections} width={report.width} height={report.height} selected={selected} onSelect={setSelected} />
        </Card>
      </div>
      <Card title="Location">
        <LocationPanel report={report} onSaved={onChange} />
      </Card>
    </div>
  );
}

export function VideoReportView({ report }: { report: Report }) {
  const { byKey } = useClasses();
  const d = report.details ?? {};
  if (report.status === "queued" || report.status === "processing") {
    return (
      <Card>
        <Spinner label={report.status === "queued" ? "Waiting in the queue…" : "Tracking objects frame by frame… this can take a few minutes on a CPU."} />
        {report.thumbnail_url && <img src={mediaUrl(report.thumbnail_url)} alt="First frame" className="mt-2 max-h-64 rounded-lg" />}
      </Card>
    );
  }
  if (report.status === "failed") {
    return <Notice tone="warn">Processing failed: {report.error}</Notice>;
  }
  const byClass = Object.entries(d.unique_by_class ?? {}).sort((a, b) => b[1] - a[1]);
  const max = Math.max(1, ...byClass.map(([, n]) => n));
  return (
    <div className="space-y-6">
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <StatCard label="Unique items (tracked)" value={report.item_count ?? 0} hint={`tracks seen in ≥ ${d.min_track_frames ?? 3} frames`} />
        <StatCard label="Busiest single frame" value={d.frame_max ?? "—"} hint="naive count: most items in one frame" />
        <StatCard label="Sum over all frames" value={fmtNumber(d.frame_sum)} hint="naive count: same item counted every frame" />
        <StatCard
          label="Processing speed"
          value={`${fmtNumber(d.processing_fps, 1)} FPS`}
          hint={`${d.frames_processed ?? "?"} frames · ${d.duration_s ?? "?"} s · ${d.device ?? ""}`}
        />
      </div>
      <div className="grid gap-6 xl:grid-cols-5">
        <Card title="Tracked video" className="xl:col-span-3">
          {report.annotated_url ? (
            <video src={mediaUrl(report.annotated_url)} controls className="w-full rounded-lg bg-black" />
          ) : (
            <p className="text-sm text-slate-500">No annotated video.</p>
          )}
          <p className="mt-2 text-xs text-slate-500">
            Each box shows its track ID; the line behind it is the object's recent path. {d.tracker ?? "ByteTrack"} · {report.model_version}
          </p>
        </Card>
        <Card title="Unique items per class" className="xl:col-span-2">
          {byClass.length ? (
            <ul className="space-y-2">
              {byClass.map(([k, n]) => (
                <li key={k}>
                  <div className="flex justify-between text-sm">
                    <ClassChip name={byKey[k]?.name ?? humanize(k)} color={byKey[k]?.color} />
                    <span className="font-medium">{n}</span>
                  </div>
                  <div className="mt-1 h-2 rounded bg-slate-100">
                    <div className="h-2 rounded" style={{ width: `${(n / max) * 100}%`, backgroundColor: byKey[k]?.color ?? "#94a3b8" }} />
                  </div>
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-sm text-slate-500">No litter was tracked in this clip.</p>
          )}
          {d.line && (
            <div className="mt-5 rounded-lg bg-slate-50 p-3 text-sm">
              <b>Counting line</b> ({d.line.join(", ")}): {d.line_count ?? 0} item(s) crossed
              {d.line_by_direction && Object.keys(d.line_by_direction).length > 0 && (
                <span className="text-slate-500"> — {Object.entries(d.line_by_direction).map(([k, v]) => `${v} ${k}`).join(", ")}</span>
              )}
            </div>
          )}
          <p className="mt-4 text-xs text-slate-500">
            Why tracking: adding up per-frame detections counts the same item many times ({fmtNumber(d.frame_sum)} here). Tracking links detections
            over time and counts each ID once. ID switches can still over-count.
          </p>
        </Card>
      </div>
      <Card title={`Tracks (${report.detections.length})`}>
        <DetectionTable detections={report.detections} width={report.width} height={report.height} video />
      </Card>
    </div>
  );
}
