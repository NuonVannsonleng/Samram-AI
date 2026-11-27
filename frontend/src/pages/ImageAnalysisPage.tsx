import { useEffect, useState } from "react";
import FileDrop from "../components/FileDrop";
import { ImageReportView } from "../components/ReportViews";
import { Button, Card, ErrorBox, PageHeader, Spinner } from "../components/ui";
import { useAsync } from "../hooks/useApi";
import { api } from "../services/api";
import type { Report } from "../types/api";

const EXTS = [".jpg", ".jpeg", ".png", ".webp"];

export default function ImageAnalysisPage() {
  const cfg = useAsync(() => api.config(), []);
  const [file, setFile] = useState<File>();
  const [preview, setPreview] = useState<string>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const [report, setReport] = useState<Report>();

  useEffect(() => {
    if (!file) return setPreview(undefined);
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const analyze = async () => {
    if (!file) return;
    setBusy(true);
    setError(undefined);
    try {
      setReport(await api.analyzeImage(file));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const reset = () => {
    setFile(undefined);
    setReport(undefined);
    setError(undefined);
  };

  return (
    <div>
      <PageHeader
        title="Image analysis"
        subtitle="Level 3: instance segmentation. Each item gets a class, a confidence score and a pixel mask; the masks give the visible litter coverage and a severity level."
        actions={report && <Button variant="secondary" onClick={reset}>Analyse another photo</Button>}
      />
      {!report && (
        <div className="grid gap-6 lg:grid-cols-2">
          <div className="space-y-4">
            <FileDrop
              accept="image/jpeg,image/png,image/webp"
              extensions={EXTS}
              maxMb={cfg.data?.max_image_mb ?? 15}
              label="Choose a photo of litter"
              onFile={(f) => {
                setFile(f);
                setError(undefined);
              }}
              onError={setError}
              disabled={busy}
            />
            {error && <ErrorBox message={error} />}
            <div className="flex items-center gap-3">
              <Button onClick={analyze} disabled={!file || busy}>{busy ? "Analysing…" : "Analyse"}</Button>
              {file && !busy && <span className="truncate text-sm text-slate-600">{file.name} · {(file.size / 1048576).toFixed(1)} MB</span>}
            </div>
            {busy && <Spinner label="Running the segmentation model…" />}
            <p className="text-xs text-slate-500">
              Tips: photograph from standing height, include the ground around the litter, avoid faces and number plates. If the photo has GPS, you can
              confirm it after the analysis; nothing is placed on the map without your confirmation.
            </p>
          </div>
          <Card title="Preview">
            {preview ? <img src={preview} alt="Selected photo" className="max-h-[28rem] w-full rounded-lg object-contain" /> : <p className="text-sm text-slate-500">No photo selected.</p>}
          </Card>
        </div>
      )}
      {report && <ImageReportView report={report} onChange={setReport} />}
    </div>
  );
}
