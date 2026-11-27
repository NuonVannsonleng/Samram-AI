import { Bar, Doughnut, Line } from "react-chartjs-2";
import { BRAND } from "../components/charts";
import ReportCard from "../components/ReportCard";
import { Card, EmptyState, ErrorBox, Notice, PageHeader, Spinner, StatCard } from "../components/ui";
import { useAsync, useClasses } from "../hooks/useApi";
import { api } from "../services/api";
import type { Severity } from "../types/api";
import { fmtCoord, fmtPercent, humanize, SEVERITY_COLORS, SEVERITY_LABELS } from "../utils/format";

function ChartBox({ children }: { children: React.ReactNode }) {
  return <div className="h-72">{children}</div>;
}

export default function AnalyticsPage() {
  const s = useAsync(() => api.stats(), []);
  const { byKey } = useClasses();
  if (s.loading) return <Spinner />;
  if (s.error || !s.data) return <ErrorBox message={s.error ?? "No data"} onRetry={s.reload} />;
  const d = s.data;
  const classes = Object.entries(d.class_distribution);
  const name = (k: string) => byKey[k]?.name ?? humanize(k);
  const color = (k: string) => byKey[k]?.color ?? "#94a3b8";
  const levels = Object.keys(SEVERITY_COLORS) as Severity[];

  return (
    <div>
      <PageHeader title="Analytics" subtitle="Summaries of the reports stored in the database. Every number on this page is computed from those records." />
      <div className="mb-6"><Notice tone="warn">{d.note}</Notice></div>
      {d.total_reports === 0 ? (
        <EmptyState title="No reports yet">Charts appear once photos or videos have been analysed.</EmptyState>
      ) : (
        <div className="space-y-6">
          <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
            <StatCard label="Reports" value={d.total_reports} />
            <StatCard label="Items detected" value={d.total_items.toLocaleString()} />
            <StatCard label="Average coverage" value={fmtPercent(d.average_coverage, 2)} hint="photos only" />
            <StatCard label="Dirty photos" value={`${d.severity_distribution.dirty} / ${d.image_reports}`} />
          </div>
          <div className="grid gap-6 xl:grid-cols-2">
            <Card title="Waste category distribution">
              <ChartBox>
                <Doughnut
                  data={{ labels: classes.map(([k]) => name(k)), datasets: [{ data: classes.map(([, n]) => n), backgroundColor: classes.map(([k]) => color(k)) }] }}
                  options={{ plugins: { legend: { position: "right" } } }}
                />
              </ChartBox>
            </Card>
            <Card title="Most frequently detected categories">
              <ChartBox>
                <Bar
                  data={{ labels: classes.slice(0, 8).map(([k]) => name(k)), datasets: [{ label: "items", data: classes.slice(0, 8).map(([, n]) => n), backgroundColor: classes.slice(0, 8).map(([k]) => color(k)) }] }}
                  options={{ indexAxis: "y", plugins: { legend: { display: false } }, scales: { x: { beginAtZero: true, ticks: { precision: 0 } } } }}
                />
              </ChartBox>
            </Card>
            <Card title="Reports over time">
              <ChartBox>
                <Line
                  data={{
                    labels: d.reports_over_time.map((p) => p.date),
                    datasets: [
                      { label: "reports", data: d.reports_over_time.map((p) => p.reports), borderColor: BRAND, backgroundColor: `${BRAND}33`, fill: true, tension: 0.25 },
                      { label: "items", data: d.reports_over_time.map((p) => p.items), borderColor: "#2563eb", tension: 0.25, yAxisID: "y1" },
                    ],
                  }}
                  options={{ scales: { y: { beginAtZero: true, ticks: { precision: 0 }, title: { display: true, text: "reports" } }, y1: { beginAtZero: true, position: "right", grid: { drawOnChartArea: false }, title: { display: true, text: "items" } } } }}
                />
              </ChartBox>
            </Card>
            <Card title="Litter severity distribution (photos)">
              <ChartBox>
                <Bar
                  data={{ labels: levels.map((l) => SEVERITY_LABELS[l]), datasets: [{ label: "photos", data: levels.map((l) => d.severity_distribution[l]), backgroundColor: levels.map((l) => SEVERITY_COLORS[l]) }] }}
                  options={{ plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true, ticks: { precision: 0 } } } }}
                />
              </ChartBox>
            </Card>
            <Card title="Reported hotspot comparison" className="xl:col-span-2">
              {d.hotspots.length ? (
                <ChartBox>
                  <Bar
                    data={{
                      labels: d.hotspots.slice(0, 10).map((h) => `${fmtCoord(h.latitude)}, ${fmtCoord(h.longitude)}`),
                      datasets: [
                        { label: "items", data: d.hotspots.slice(0, 10).map((h) => h.items), backgroundColor: BRAND },
                        { label: "reports", data: d.hotspots.slice(0, 10).map((h) => h.reports), backgroundColor: "#94a3b8" },
                        { label: "avg coverage %", data: d.hotspots.slice(0, 10).map((h) => h.average_coverage), backgroundColor: "#ea580c", yAxisID: "y1" },
                      ],
                    }}
                    options={{ scales: { y: { beginAtZero: true, ticks: { precision: 0 } }, y1: { beginAtZero: true, position: "right", grid: { drawOnChartArea: false } } } }}
                  />
                </ChartBox>
              ) : (
                <p className="text-sm text-slate-500">No located reports yet. Hotspots group reports within ~550 m of each other.</p>
              )}
            </Card>
          </div>
          <Card title="Recent environmental observations">
            <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">{d.recent.map((r) => <ReportCard key={r.id} report={r} />)}</div>
          </Card>
        </div>
      )}
    </div>
  );
}
