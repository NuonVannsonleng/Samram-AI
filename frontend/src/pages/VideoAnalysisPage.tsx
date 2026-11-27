import { useState } from "react";
import FileDrop from "../components/FileDrop";
import ReportCard from "../components/ReportCard";
import { VideoReportView } from "../components/ReportViews";
import { Button, Card, ErrorBox, PageHeader } from "../components/ui";
import { useAsync, useInterval } from "../hooks/useApi";
import { api } from "../services/api";
import type { Report } from "../types/api";
import { parseLine } from "../utils/format";

const EXTS = [".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"];
const LINES: Record<string, string> = {
  none: "",
  bottom: "0,0.75,1,0.75",
  middle: "0,0.5,1,0.5",
  vertical: "0.5,0,0.5,1",
  custom: "",
};

export default function VideoAnalysisPage() {
  const cfg = useAsync(() => api.config(), []);
  const previous = useAsync(() => api.reports({ media_type: "video", limit: 6 }), []);
  const [file, setFile] = useState<File>();
  const [lineMode, setLineMode] = useState("none");
  const [customLine, setCustomLine] = useState("0,0.75,1,0.75");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const [report, setReport] = useState<Report>();

  const running = report?.status === "queued" || report?.status === "processing";
  useInterval(
    async () => {
      if (!report) return;
      try {
        const r = await api.report(report.id);
        setReport(r);
        if (r.status === "done" || r.status === "failed") previous.reload();
      } catch (e) {
        setError((e as Error).message);
      }
    },
    1500,
    running,
  );

  const upload = async () => {
    if (!file) return;
    let line: number[] | undefined;
    if (lineMode !== "none") {
      const parsed = parseLine(lineMode === "custom" ? customLine : LINES[lineMode]);
      if (typeof parsed === "string") return setError(parsed);
      line = parsed;
    }
    setBusy(true);
    setError(undefined);
    try {
      setReport(await api.analyzeVideo(file, line));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div>
      <PageHeader
        title="Video analysis"
        subtitle="Level 4: the detector runs on every frame and ByteTrack links the detections, so each litter item gets one ID and is counted once."
        actions={report && !running && <Button variant="secondary" onClick={() => { setReport(undefined); setFile(undefined); }}>Analyse another video</Button>}
      />
      {!report && (
        <div className="grid gap-6 lg:grid-cols-2">
          <div className="space-y-4">
            <FileDrop
              accept="video/*"
              extensions={EXTS}
              maxMb={cfg.data?.max_video_mb ?? 200}
              label="Choose a short video clip"
              onFile={(f) => { setFile(f); setError(undefined); }}
              onError={setError}
              disabled={busy}
            />
            <Card title="Counting line (optional)">
              <div className="grid gap-2 text-sm sm:grid-cols-2">
                {[
                  ["none", "No line — count all unique items"],
                  ["bottom", "Horizontal, 75% down (walking forward)"],
                  ["middle", "Horizontal, middle"],
                  ["vertical", "Vertical, middle (panning)"],
                  ["custom", "Custom x1,y1,x2,y2 (0–1)"],
                ].map(([k, label]) => (
                  <label key={k} className="flex items-center gap-2">
                    <input type="radio" name="line" value={k} checked={lineMode === k} onChange={() => setLineMode(k)} className="accent-brand-600" />
                    {label}
                  </label>
                ))}
              </div>
              {lineMode === "custom" && (
                <input
                  value={customLine}
                  onChange={(e) => setCustomLine(e.target.value)}
                  className="mt-3 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm font-mono"
                  aria-label="Custom counting line"
                />
              )}
              <p className="mt-3 text-xs text-slate-500">An item is counted on the line once, when the centre of its box crosses it.</p>
            </Card>
            {error && <ErrorBox message={error} />}
            <div className="flex items-center gap-3">
              <Button onClick={upload} disabled={!file || busy}>{busy ? "Uploading…" : "Upload and analyse"}</Button>
              {file && <span className="truncate text-sm text-slate-600">{file.name} · {(file.size / 1048576).toFixed(1)} MB</span>}
            </div>
            <p className="text-xs text-slate-500">
              Clips up to {cfg.data?.max_video_seconds ?? 120} s. Walk or pan slowly; fast or shaky movement causes ID switches (one item counted twice).
            </p>
          </div>
          <Card title="Previous videos">
            {previous.data?.items.length ? (
              <div className="grid gap-3">{previous.data.items.map((r) => <ReportCard key={r.id} report={r} />)}</div>
            ) : (
              <p className="text-sm text-slate-500">No videos analysed yet.</p>
            )}
          </Card>
        </div>
      )}
      {report && (
        <>
          {error && <ErrorBox message={error} />}
          <VideoReportView report={report} />
        </>
      )}
    </div>
  );
}
