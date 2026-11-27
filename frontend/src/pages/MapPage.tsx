import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { Circle, CircleMarker, MapContainer, Popup, TileLayer, Tooltip } from "react-leaflet";
import { DEFAULT_CENTER, OSM_ATTRIBUTION, OSM_TILES } from "../components/LocationPanel";
import { Card, ErrorBox, Notice, PageHeader, SeverityBadge } from "../components/ui";
import { useAsync, useClasses } from "../hooks/useApi";
import { api, mediaUrl } from "../services/api";
import type { ReportFilters, Severity } from "../types/api";
import { fmtDate, fmtPercent, SEVERITY_COLORS, severityColor } from "../utils/format";

export default function MapPage() {
  const { list: classes } = useClasses();
  const [filters, setFilters] = useState<ReportFilters>({});
  const [showHotspots, setShowHotspots] = useState(false);
  const located = useAsync(() => api.reports({ ...filters, has_location: true, status: "done", limit: 500 }), [JSON.stringify(filters)]);
  const all = useAsync(() => api.reports({ ...filters, status: "done", limit: 1 }), [JSON.stringify(filters)]);
  const stats = useAsync(() => api.stats(), []);

  const center = useMemo<[number, number]>(() => {
    const pts = located.data?.items ?? [];
    if (!pts.length) return DEFAULT_CENTER;
    return [pts.reduce((s, r) => s + (r.latitude ?? 0), 0) / pts.length, pts.reduce((s, r) => s + (r.longitude ?? 0), 0) / pts.length];
  }, [located.data]);

  const set = (k: keyof ReportFilters, v: string) => setFilters((f) => ({ ...f, [k]: v || undefined }));
  const input = "rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm";

  return (
    <div>
      <PageHeader
        title="Litter map"
        subtitle="Reports appear here only after the user confirmed a location (photo GPS or a point chosen on the map). Photos without a confirmed location are never placed on the map."
      />
      <Card className="mb-4">
        <div className="flex flex-wrap items-end gap-3">
          <label className="text-xs text-slate-500">From<br /><input type="date" className={input} onChange={(e) => set("date_from", e.target.value)} /></label>
          <label className="text-xs text-slate-500">To<br /><input type="date" className={input} onChange={(e) => set("date_to", e.target.value)} /></label>
          <label className="text-xs text-slate-500">
            Severity<br />
            <select className={input} onChange={(e) => set("severity", e.target.value)} defaultValue="">
              <option value="">All</option>
              <option value="clean">Clean</option>
              <option value="moderate">Moderate</option>
              <option value="dirty">Dirty</option>
            </select>
          </label>
          <label className="text-xs text-slate-500">
            Category<br />
            <select className={input} onChange={(e) => set("class_name", e.target.value)} defaultValue="">
              <option value="">All</option>
              {classes.map((c) => <option key={c.key} value={c.key}>{c.name}</option>)}
            </select>
          </label>
          <label className="flex items-center gap-2 pb-2 text-sm text-slate-700">
            <input type="checkbox" checked={showHotspots} onChange={(e) => setShowHotspots(e.target.checked)} className="accent-brand-600" />
            Hotspot areas (~550 m)
          </label>
          <div className="ml-auto pb-2 text-sm text-slate-600">
            {located.data ? `${located.data.total} located of ${all.data?.total ?? "?"} matching reports` : ""}
          </div>
        </div>
      </Card>
      {located.error && <ErrorBox message={located.error} onRetry={located.reload} />}
      <div className="relative h-[65vh] min-h-[400px] overflow-hidden rounded-xl border border-slate-200">
        <MapContainer key={center.join(",")} center={center} zoom={located.data?.items.length ? 14 : 12} className="h-full w-full">
          <TileLayer url={OSM_TILES} attribution={OSM_ATTRIBUTION} />
          {showHotspots &&
            stats.data?.hotspots.map((h, i) => (
              <Circle key={i} center={[h.latitude, h.longitude]} radius={275} pathOptions={{ color: "#7c3aed", weight: 1, fillOpacity: Math.min(0.15 + h.reports * 0.05, 0.5) }}>
                <Tooltip>{h.reports} report(s), {h.items} item(s){h.average_coverage !== null ? `, avg coverage ${fmtPercent(h.average_coverage)}` : ""}</Tooltip>
              </Circle>
            ))}
          {located.data?.items.map((r) => (
            <CircleMarker
              key={r.id}
              center={[r.latitude!, r.longitude!]}
              radius={9}
              pathOptions={{ color: "#fff", weight: 2, fillColor: severityColor(r.litter_score), fillOpacity: 0.95 }}
            >
              <Popup>
                <div className="w-52 space-y-1 text-sm">
                  {r.thumbnail_url && <img src={mediaUrl(r.thumbnail_url)} alt="" className="mb-1 h-28 w-full rounded object-cover" />}
                  <div className="flex items-center justify-between">
                    <b>#{r.id} {r.media_type === "video" ? "Video" : "Photo"}</b>
                    <SeverityBadge level={r.litter_score} />
                  </div>
                  <div>{r.item_count ?? 0} item(s){r.coverage_percent !== null && ` · ${fmtPercent(r.coverage_percent)} coverage`}</div>
                  <div className="text-xs text-slate-500">{fmtDate(r.created_at)} · location {r.location_source === "exif" ? "from photo GPS" : "chosen on map"}</div>
                  <Link to={`/reports/${r.id}`} className="font-medium text-brand-700">Open report →</Link>
                </div>
              </Popup>
            </CircleMarker>
          ))}
        </MapContainer>
        <div className="absolute bottom-4 left-4 z-[1000] rounded-lg bg-white/95 p-3 text-xs shadow">
          {(Object.keys(SEVERITY_COLORS) as Severity[]).map((s) => (
            <div key={s} className="flex items-center gap-2">
              <span className="h-3 w-3 rounded-full" style={{ backgroundColor: SEVERITY_COLORS[s] }} /> {s[0].toUpperCase() + s.slice(1)}
            </div>
          ))}
          <div className="flex items-center gap-2"><span className="h-3 w-3 rounded-full bg-slate-500" /> Video (count only)</div>
        </div>
      </div>
      {located.data && located.data.total === 0 && (
        <div className="mt-4"><Notice>No located reports match. After analysing a photo, confirm its location in the Location panel.</Notice></div>
      )}
    </div>
  );
}
