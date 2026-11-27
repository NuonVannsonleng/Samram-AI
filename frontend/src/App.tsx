import { BrowserRouter, Link, Route, Routes } from "react-router-dom";
import Layout from "./components/Layout";
import AnalyticsPage from "./pages/AnalyticsPage";
import ImageAnalysisPage from "./pages/ImageAnalysisPage";
import MapPage from "./pages/MapPage";
import OverviewPage from "./pages/OverviewPage";
import PerformancePage from "./pages/PerformancePage";
import ReportPage from "./pages/ReportPage";
import VideoAnalysisPage from "./pages/VideoAnalysisPage";
import "./components/charts";

function NotFound() {
  return (
    <div className="py-20 text-center">
      <h1 className="text-2xl font-semibold">Page not found</h1>
      <Link to="/" className="mt-4 inline-block text-brand-700 hover:underline">Back to the overview</Link>
    </div>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route path="/" element={<OverviewPage />} />
          <Route path="/image" element={<ImageAnalysisPage />} />
          <Route path="/video" element={<VideoAnalysisPage />} />
          <Route path="/map" element={<MapPage />} />
          <Route path="/analytics" element={<AnalyticsPage />} />
          <Route path="/models" element={<PerformancePage />} />
          <Route path="/reports/:id" element={<ReportPage />} />
          <Route path="*" element={<NotFound />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}
