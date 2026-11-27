import { useState } from "react";
import { Bar } from "react-chartjs-2";
import { PALETTE } from "../components/charts";
import DataTable from "../components/DataTable";
import { Card, EmptyState, ErrorBox, Notice, PageHeader, Spinner } from "../components/ui";
import { useAsync } from "../hooks/useApi";
import { api, mediaUrl } from "../services/api";
import type { Performance, Row } from "../types/api";

const LEVELS = [
  {
    id: 1,
    title: "Level 1 — Image classification",
    model: "Custom CNN (from scratch) vs MobileNetV2 / EfficientNet-B0 (ImageNet transfer learning)",
    task: "One cropped litter object → one of 8 classes. Selected by validation macro-F1 because classes are imbalanced.",
    results: "classification_results",
    perClass: "classification_per_class",
    metrics: [
      { key: "test_macro_f1", label: "test macro-F1" },
      { key: "test_accuracy", label: "test accuracy" },
    ],
    columns: ["run", "arch", "data", "pretrained", "params_millions", "epochs_run", "best_epoch", "val_macro_f1", "test_accuracy", "test_macro_precision", "test_macro_recall", "test_macro_f1", "infer_ms_cpu", "train_minutes"],
    plots: ["classification_curves", "confusion_matrices", "classification_examples"],
  },
  {
    id: 2,
    title: "Level 2 — Object detection",
    model: "YOLOv8n / YOLOv8s, pretrained on COCO, fine-tuned on TACO (+ Cambodian photos)",
    task: "Street image → boxes, classes and confidences. mAP50 = average precision when a box counts as correct at IoU ≥ 0.5.",
    results: "detection_results",
    perClass: "detection_per_class",
    extra: ["detection_errors"],
    metrics: [
      { key: "test_box_map50", label: "test mAP50" },
      { key: "test_box_map50_95", label: "test mAP50-95" },
      { key: "cambodia_box_map50", label: "Cambodian test mAP50" },
    ],
    columns: ["run", "model", "data", "imgsz", "epochs_run", "test_box_map50", "test_box_map50_95", "test_box_precision", "test_box_recall", "test_coco_ap_small", "test_coco_ap_medium", "test_coco_ap_large", "cambodia_box_map50", "latency_ms_gpu", "latency_ms_cpu", "params_millions", "train_minutes"],
    plots: ["detection_curves", "detection_examples"],
  },
  {
    id: 3,
    title: "Level 3 — Instance segmentation, coverage and severity",
    model: "YOLOv8n-seg / YOLOv8s-seg (the model used by this app for photos)",
    task: "Pixel mask per object → visible coverage % and severity. Coverage from masks is compared with coverage from boxes (RQ4).",
    results: "segmentation_results",
    perClass: "segmentation_per_class",
    extra: ["coverage_summary", "segmentation_errors"],
    metrics: [
      { key: "test_mask_map50", label: "test mask mAP50" },
      { key: "test_mask_map50_95", label: "test mask mAP50-95" },
      { key: "test_box_map50", label: "test box mAP50" },
    ],
    columns: ["run", "model", "data", "epochs_run", "test_mask_map50", "test_mask_map50_95", "test_mask_precision", "test_mask_recall", "test_box_map50", "cambodia_mask_map50", "latency_ms_gpu", "latency_ms_cpu", "train_minutes"],
    plots: ["segmentation_curves", "segmentation_examples", "coverage", "segmentation_overlays"],
  },
  {
    id: 4,
    title: "Level 4 — Video tracking and counting",
    model: "Best Level 2 detector + ByteTrack (Kalman filter, IoU matching in two stages)",
    task: "Video → one ID per object. Counts compared with manual counts: unique tracks vs naive frame-by-frame counting.",
    results: "tracking_results",
    extra: ["tracking_per_class", "tracking_sensitivity", "tracking_speed"],
    metrics: [
      { key: "tracking_mae", label: "MAE tracking" },
      { key: "frame_max_mae", label: "MAE frame max" },
      { key: "line_mae", label: "MAE line" },
    ],
    columns: undefined,
    plots: ["tracking"],
  },
];

const LIMITATIONS = [
  "TACO is small (1,500 images) and imbalanced; glass and cigarette butts have few test examples, so their per-class scores are uncertain.",
  "Most cigarette butts are tiny (< 0.1% of the image); small objects are the hardest case for every detector.",
  "Coverage measures the visible area in one photo; it depends on camera distance and angle and is not the physical amount of litter.",
  "Severity thresholds are a proposed heuristic, not validated against field surveys.",
  "Tracking counts depend on slow, steady filming; ID switches over-count and merges under-count.",
  "Results on TACO (mostly European scenes) may not transfer to Phnom Penh; the Cambodian test subset measures this where available.",
];

function MetricBars({ rows, metrics, label = "run" }: { rows: Row[]; metrics: { key: string; label: string }[]; label?: string }) {
  const present = metrics.filter((m) => rows.some((r) => typeof r[m.key] === "number"));
  if (!present.length) return null;
  return (
    <div className="h-64">
      <Bar
        data={{
          labels: rows.map((r) => String(r[label])),
          datasets: present.map((m, i) => ({ label: m.label, data: rows.map((r) => (typeof r[m.key] === "number" ? (r[m.key] as number) : null)), backgroundColor: PALETTE[i] })),
        }}
        options={{ scales: { y: { beginAtZero: true } } }}
      />
    </div>
  );
}

function PerClassChart({ rows }: { rows: Row[] }) {
  const test = rows.filter((r) => (r.split ?? "test") === "test" && (r.kind === undefined || r.kind === "mask" || r.kind === "box"));
  const kinds = [...new Set(test.map((r) => String(r.kind ?? "")))];
  const use = kinds.includes("mask") ? test.filter((r) => r.kind === "mask") : test;
  const metric = use.some((r) => typeof r.ap50 === "number") ? "ap50" : "f1";
  const runs = [...new Set(use.map((r) => String(r.run)))];
  const classes = [...new Set(use.map((r) => String(r.class)))];
  if (!runs.length) return null;
  return (
    <div className="h-72">
      <Bar
        data={{
          labels: classes,
          datasets: runs.map((run, i) => ({
            label: run,
            backgroundColor: PALETTE[i % PALETTE.length],
            data: classes.map((c) => {
              const r = use.find((x) => x.run === run && x.class === c);
              return r && typeof r[metric] === "number" ? (r[metric] as number) : null;
            }),
          })),
        }}
        options={{ scales: { y: { beginAtZero: true, max: 1, title: { display: true, text: metric } } } }}
      />
    </div>
  );
}

function Plots({ perf, groups }: { perf: Performance; groups: string[] }) {
  const [big, setBig] = useState<string>();
  const items = groups.flatMap((g) => (perf.plots[g] ?? []).map((p) => ({ ...p, group: g })));
  if (!items.length) return null;
  return (
    <div>
      <h3 className="mb-2 text-sm font-semibold text-slate-700">Figures</h3>
      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
        {items.map((p) => (
          <button key={p.url} onClick={() => setBig(p.url)} className="overflow-hidden rounded-lg border border-slate-200 bg-white text-left hover:border-brand-300">
            <img src={mediaUrl(p.url)} alt={p.name} className="h-40 w-full object-contain" loading="lazy" />
            <div className="truncate border-t border-slate-100 px-2 py-1 text-xs text-slate-600">{p.group} · {p.name}</div>
          </button>
        ))}
      </div>
      {big && (
        <div className="fixed inset-0 z-[2000] flex items-center justify-center bg-black/70 p-6" onClick={() => setBig(undefined)} role="dialog">
          <img src={mediaUrl(big)} alt="" className="max-h-full max-w-full rounded-lg bg-white" />
        </div>
      )}
    </div>
  );
}

export default function PerformancePage() {
  const p = useAsync(() => api.performance(), []);
  if (p.loading) return <Spinner />;
  if (p.error || !p.data) return <ErrorBox message={p.error ?? "No data"} onRetry={p.reload} />;
  const perf = p.data;
  const t = (name: string) => perf.tables[name]?.rows ?? [];

  return (
    <div>
      <PageHeader
        title="AI model performance"
        subtitle="Measured results of every experiment, read from the CSV and image files the Colab notebooks write to experiments/. Nothing on this page is typed in by hand."
      />
      {!perf.has_results && (
        <div className="mb-6">
          <Notice tone="warn">
            No experiment results yet. Run notebooks 01–04 in Google Colab, download the result zips and copy their <code>experiments/metrics</code> and{" "}
            <code>experiments/plots</code> folders into the repository. This page updates automatically.
          </Notice>
        </div>
      )}

      {t("dataset_statistics").length > 0 && (
        <Card title="Dataset" className="mb-6">
          <DataTable rows={t("dataset_statistics")} columns={["name", "instances_total", "instances_train", "instances_val", "instances_test", "images_train", "images_val", "images_test", "size_tiny", "size_small", "size_medium", "size_large"]} />
          <div className="mt-4"><Plots perf={perf} groups={["overview"]} /></div>
        </Card>
      )}

      <div className="space-y-6">
        {LEVELS.map((lvl) => {
          const rows = t(lvl.results);
          const summaryRows = lvl.id === 4 ? rows.filter((r) => r.video === "ALL") : rows;
          return (
            <Card key={lvl.id} title={lvl.title}>
              <p className="text-sm text-slate-700"><b>Model:</b> {lvl.model}</p>
              <p className="mt-1 text-sm text-slate-600">{lvl.task}</p>
              {rows.length === 0 ? (
                <div className="mt-4"><EmptyState title="Not run yet">Results appear after notebook 0{lvl.id} has been run and its outputs copied into the repository.</EmptyState></div>
              ) : (
                <div className="mt-4 space-y-5">
                  <MetricBars rows={summaryRows} metrics={lvl.metrics} />
                  <DataTable rows={summaryRows} columns={lvl.columns} transpose />
                  {lvl.id === 4 && <DataTable rows={rows.filter((r) => r.video !== "ALL")} columns={["run", "video", "manual_total", "tracking", "frame_max", "frame_sum", "line", "tracking_abs_error", "frame_max_abs_error", "processing_fps"]} />}
                  {lvl.perClass && t(lvl.perClass).length > 0 && (
                    <div>
                      <h3 className="mb-2 text-sm font-semibold text-slate-700">Per class (test split)</h3>
                      <PerClassChart rows={t(lvl.perClass)} />
                    </div>
                  )}
                  {(lvl.extra ?? []).filter((e) => t(e).length).map((e) => (
                    <div key={e}>
                      <h3 className="mb-2 text-sm font-semibold text-slate-700">{perf.tables[e].title}</h3>
                      <DataTable rows={t(e)} />
                    </div>
                  ))}
                </div>
              )}
              <div className="mt-5"><Plots perf={perf} groups={lvl.plots} /></div>
            </Card>
          );
        })}
        <Card title="Known limitations">
          <ul className="list-disc space-y-1 pl-5 text-sm text-slate-700">
            {LIMITATIONS.map((l) => <li key={l}>{l}</li>)}
          </ul>
        </Card>
      </div>
    </div>
  );
}
