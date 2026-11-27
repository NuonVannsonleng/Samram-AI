import { useState } from "react";
import { CircleMarker, MapContainer, TileLayer, Tooltip, useMapEvents } from "react-leaflet";
import { api } from "../services/api";
import type { LatLon, Report } from "../types/api";
import { fmtCoord } from "../utils/format";
import { Button, Notice } from "./ui";

// Map view only (not report data): central Phnom Penh.
export const DEFAULT_CENTER: [number, number] = [11.5564, 104.9282];
export const OSM_TILES = "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png";
export const OSM_ATTRIBUTION = '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors';

function ClickToPick({ onPick }: { onPick: (p: LatLon) => void }) {
  useMapEvents({ click: (e) => onPick({ latitude: +e.latlng.lat.toFixed(6), longitude: +e.latlng.lng.toFixed(6) }) });
  return null;
}

/** A location is saved only after the user confirms it: either the photo's own GPS (EXIF)
 *  or a point they click on the map. Photos without GPS never get a made-up position. */
export default function LocationPanel({ report, onSaved }: { report: Report; onSaved: (r: Report) => void }) {
  const saved = report.latitude !== null && report.longitude !== null ? { latitude: report.latitude, longitude: report.longitude } : null;
  const [picked, setPicked] = useState<LatLon | null>(null);
  const [editing, setEditing] = useState(!saved);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const exif = report.suggested_location;

  const save = async (loc: LatLon | null, source: "exif" | "manual") => {
    setBusy(true);
    setError(undefined);
    try {
      const r = await api.setLocation(report.id, loc, source);
      onSaved(r);
      setPicked(null);
      setEditing(!loc);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const focus = picked ?? (editing ? exif : saved) ?? saved ?? exif;
  const center: [number, number] = focus ? [focus.latitude, focus.longitude] : DEFAULT_CENTER;

  return (
    <div className="space-y-3">
      {saved && !editing ? (
        <Notice>
          Location saved ({report.location_source === "exif" ? "from photo GPS" : "chosen on map"}): {fmtCoord(saved.latitude)}, {fmtCoord(saved.longitude)}. This report appears on the litter map.
        </Notice>
      ) : exif ? (
        <Notice>
          This photo contains a GPS position: <b>{fmtCoord(exif.latitude)}, {fmtCoord(exif.longitude)}</b>. It is not saved until you confirm it.
        </Notice>
      ) : (
        <Notice tone="warn">This photo has no GPS position. Click on the map where it was taken, or skip: reports without a location are kept but not shown on the map.</Notice>
      )}

      <div className="h-64 overflow-hidden rounded-lg border border-slate-200">
        <MapContainer key={`${center[0]},${center[1]}`} center={center} zoom={focus ? 16 : 13} className="h-full w-full">
          <TileLayer url={OSM_TILES} attribution={OSM_ATTRIBUTION} />
          {editing && <ClickToPick onPick={setPicked} />}
          {saved && !picked && (
            <CircleMarker center={[saved.latitude, saved.longitude]} radius={9} pathOptions={{ color: "#227a70", fillOpacity: 0.8 }}>
              <Tooltip>Saved location</Tooltip>
            </CircleMarker>
          )}
          {editing && exif && !picked && (
            <CircleMarker center={[exif.latitude, exif.longitude]} radius={9} pathOptions={{ color: "#2563eb", dashArray: "4", fillOpacity: 0.4 }}>
              <Tooltip>Photo GPS (not saved)</Tooltip>
            </CircleMarker>
          )}
          {picked && (
            <CircleMarker center={[picked.latitude, picked.longitude]} radius={9} pathOptions={{ color: "#ea580c", fillOpacity: 0.7 }}>
              <Tooltip>Your choice (not saved yet)</Tooltip>
            </CircleMarker>
          )}
        </MapContainer>
      </div>

      <div className="flex flex-wrap gap-2">
        {editing ? (
          <>
            {picked && (
              <Button disabled={busy} onClick={() => save(picked, "manual")}>
                Save chosen location
              </Button>
            )}
            {exif && !picked && (
              <Button disabled={busy} onClick={() => save(exif, "exif")}>
                Use photo GPS
              </Button>
            )}
            {!picked && <span className="self-center text-sm text-slate-500">{exif ? "or click the map to choose another point" : "Click the map to choose a point"}</span>}
            {picked && (
              <Button variant="secondary" onClick={() => setPicked(null)}>
                Clear
              </Button>
            )}
            {saved && (
              <Button variant="secondary" onClick={() => { setEditing(false); setPicked(null); }}>
                Cancel
              </Button>
            )}
          </>
        ) : (
          <>
            <Button variant="secondary" onClick={() => setEditing(true)}>
              Change location
            </Button>
            <Button variant="danger" disabled={busy} onClick={() => save(null, "manual")}>
              Remove location
            </Button>
          </>
        )}
      </div>
      {error && <p className="text-sm text-red-700">{error}</p>}
    </div>
  );
}
