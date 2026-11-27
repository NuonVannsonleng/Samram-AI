import { Link } from "react-router-dom";
import { useAsync } from "../hooks/useApi";
import { api } from "../services/api";
import ReportCard from "../components/ReportCard";
import { Card, EmptyState, ErrorBox, Notice, PageHeader, Spinner, StatCard } from "../components/ui";
import { fmtCoord, fmtPercent } from "../utils/format";

const LEVELS = [
  { n: 1, title: "Classification", q: "What is this object?", out: "class of one litter crop" },
  { n: 2, title: "Detection", q: "Where are the objects?", out: "boxes + classes (YOLOv8)" },
  { n: 3, title: "Segmentation", q: "How much area is covered?", out: "masks, coverage %, severity" },
  { n: 4, title: "Tracking", q: "How many unique objects?", out: "track IDs in video (ByteTrack)" },
];

export default function OverviewPage() {
  const s = useAsync(() => api.stats(), []);
  return (
    <div>
      <PageHeader
        title="Samram AI — litter monitoring"
        subtitle="Upload photos or short videos of litter in Phnom Penh. Samram AI finds each item, outlines it, measures how much of the scene it covers, rates the severity and suggests how to dispose of it."
        actions={
          <div className="flex gap-2">
            <Link to="/image" className="rounded-lg bg-brand-600 px-4 py-2 text-sm font-medium text-white hover:bg-brand-700">Analyse a photo</Link>
            <Link to="/video" className="rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50">Analyse a video</Link>
          </div>
        }
      />

      <div className="mb-6 grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        {LEVELS.map((l) => (
          <div key={l.n} className="rounded-xl border border-slate-200 bg-white p-4">
            <div className="text-xs font-semibold uppercase tracking-wide text-brand-600">Level {l.n}</div>
            <div className="mt-1 font-semibold text-slate-900">{l.title}</div>
            <div className="text-sm text-slate-600">{l.q}</div>
            <div className="mt-2 text-xs text-slate-500">→ {l.out}</div>
          </div>
        ))}
      </div>

      {s.loading && <Spinner />}
      {s.error && <ErrorBox message={s.error} onRetry={s.reload} />}
      {s.data && (
        <>
          <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
            <StatCard label="Total reports" value={s.data.total_reports} hint={`${s.data.image_reports} photos · ${s.data.video_reports} videos`} />
            <StatCard label="Litter items detected" value={s.data.total_items.toLocaleString()} />
            <StatCard label="Average visible coverage" value={fmtPercent(s.data.average_coverage, 2)} hint="photos only" />
            <StatCard label="Reports with location" value={s.data.located_reports} hint={`${s.data.hotspots.length} hotspot area(s)`} />
          </div>
          <div className="mt-6 grid gap-6 xl:grid-cols-3">
            <Card title="Recent reports" className="xl:col-span-2">
              {s.data.recent.length ? (
                <div className="grid gap-3 sm:grid-cols-2">
                  {s.data.recent.slice(0, 6).map((r) => <ReportCard key={r.id} report={r} />)}
                </div>
              ) : (
                <EmptyState title="No reports yet">Analyse a photo to create the first report.</EmptyState>
              )}
            </Card>
            <Card title="Reported hotspots">
              {s.data.hotspots.length ? (
                <ol className="space-y-2 text-sm">
                  {s.data.hotspots.slice(0, 6).map((h, i) => (
                    <li key={i} className="flex justify-between gap-3 border-b border-slate-100 pb-2">
                      <span className="text-slate-600">{fmtCoord(h.latitude)}, {fmtCoord(h.longitude)}</span>
                      <span className="whitespace-nowrap font-medium">{h.items} items · {h.reports} rep.</span>
                    </li>
                  ))}
                </ol>
              ) : (
                <p className="text-sm text-slate-500">No located reports yet. Confirm a location after analysing a photo.</p>
              )}
              <Link to="/map" className="mt-3 inline-block text-sm font-medium text-brand-700 hover:underline">Open the map →</Link>
            </Card>
          </div>
          <div className="mt-6">
            <Notice>{s.data.note}</Notice>
          </div>
        </>
      )}
    </div>
  );
}
