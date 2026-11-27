// Types mirroring backend/app/schemas. Pixel coordinates: top-left origin, in the analysed image.

export type Severity = "clean" | "moderate" | "dirty";
export type MediaType = "image" | "video";
export type ReportStatus = "queued" | "processing" | "done" | "failed";

export interface BBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface Detection {
  id: number;
  class_id: number;
  class_name: string;
  display_name: string;
  confidence: number;
  bbox: BBox;
  mask_area: number | null;
  polygon: number[][] | null;
  tracking_id: number | null;
  frames_seen: number | null;
  recycling: { recyclability: string; recommendation: string };
}

export interface LatLon {
  latitude: number;
  longitude: number;
}

export interface ReportSummary {
  id: number;
  media_type: MediaType;
  status: ReportStatus;
  original_url: string;
  annotated_url: string | null;
  thumbnail_url: string | null;
  latitude: number | null;
  longitude: number | null;
  location_source: "exif" | "manual" | null;
  litter_score: Severity | null;
  coverage_percent: number | null;
  item_count: number | null;
  class_counts: Record<string, number>;
  created_at: string;
}

export interface SeverityDetails {
  level: Severity;
  level_index: number;
  coverage_level: Severity;
  count_level: Severity;
  coverage_percent: number;
  count: number;
  rule: string;
}

export interface VideoDetails {
  thumbnail?: string;
  duration_s?: number | null;
  frames_processed?: number;
  video_fps?: number;
  processing_fps?: number;
  device?: string;
  unique_by_class?: Record<string, number>;
  track_ids_total?: number;
  frame_max?: number;
  frame_sum?: number;
  line?: number[] | null;
  line_count?: number | null;
  line_by_direction?: Record<string, number> | null;
  min_track_frames?: number;
  tracker?: string;
}

export interface Report extends ReportSummary {
  original_filename: string | null;
  error: string | null;
  width: number | null;
  height: number | null;
  suggested_location: LatLon | null;
  coverage_method: "mask" | "box" | null;
  inference_time: number | null;
  model_version: string | null;
  details: ({ severity?: SeverityDetails; conf_threshold?: number } & VideoDetails) | null;
  detections: Detection[];
}

export interface ReportList {
  total: number;
  items: ReportSummary[];
}

export interface ModelStatus {
  loaded: boolean;
  version?: string | null;
  task?: string | null;
  path?: string | null;
  error?: string | null;
}

export interface Health {
  status: "ok" | "degraded";
  database: boolean;
  models: Record<string, ModelStatus>;
  video_queue: number;
}

export interface Hotspot {
  latitude: number;
  longitude: number;
  reports: number;
  items: number;
  average_coverage: number | null;
  dirty_reports: number;
  report_ids: number[];
}

export interface Stats {
  total_reports: number;
  image_reports: number;
  video_reports: number;
  total_items: number;
  average_coverage: number | null;
  located_reports: number;
  severity_distribution: Record<Severity, number>;
  class_distribution: Record<string, number>;
  reports_over_time: { date: string; reports: number; items: number }[];
  hotspots: Hotspot[];
  recent: ReportSummary[];
  note: string;
}

export interface WasteClass {
  id: number;
  key: string;
  name: string;
  color: string;
  description: string;
  examples: string[];
  recyclability: string;
  recommendation: string;
}

export interface ClassesResponse {
  classes: WasteClass[];
  disclaimer: string;
}

export interface AppConfig {
  max_image_mb: number;
  max_video_mb: number;
  max_video_seconds: number;
  conf_threshold: number;
  scoring: {
    rule: string;
    coverage_percent: { moderate_from: number; dirty_from: number };
    object_count: { moderate_from: number; dirty_from: number };
  };
}

export type Row = Record<string, string | number | null>;

export interface Performance {
  tables: Record<string, { title: string; rows: Row[] }>;
  dataset_summary: Record<string, unknown> | null;
  plots: Record<string, { name: string; url: string }[]>;
  has_results: boolean;
}

export interface ReportFilters {
  media_type?: MediaType;
  severity?: Severity;
  class_name?: string;
  date_from?: string;
  date_to?: string;
  has_location?: boolean;
  status?: ReportStatus;
  limit?: number;
  offset?: number;
}
