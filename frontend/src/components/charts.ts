import {
  ArcElement,
  BarElement,
  CategoryScale,
  Chart as ChartJS,
  Filler,
  Legend,
  LinearScale,
  LineElement,
  PointElement,
  Tooltip,
} from "chart.js";

ChartJS.register(ArcElement, BarElement, CategoryScale, Filler, Legend, LinearScale, LineElement, PointElement, Tooltip);
ChartJS.defaults.font.family = "Inter, system-ui, Segoe UI, Roboto, sans-serif";
ChartJS.defaults.color = "#475569";
ChartJS.defaults.maintainAspectRatio = false;

export const BRAND = "#2f978a";
export const PALETTE = ["#2f978a", "#2563eb", "#ea580c", "#9333ea", "#ca8a04", "#db2777", "#0891b2", "#64748b"];
