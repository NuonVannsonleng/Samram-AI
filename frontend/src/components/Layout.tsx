import { useState } from "react";
import { NavLink, Outlet } from "react-router-dom";
import { useAsync, useInterval } from "../hooks/useApi";
import { api } from "../services/api";

const NAV = [
  { to: "/", label: "Overview", icon: "M3 12l9-8 9 8M5 10v10h14V10" },
  { to: "/image", label: "Image analysis", icon: "M4 5h16v14H4zM4 15l4-4 5 5 3-3 4 4M15 9h.01" },
  { to: "/video", label: "Video analysis", icon: "M4 6h11v12H4zM15 10l5-3v10l-5-3" },
  { to: "/map", label: "Litter map", icon: "M9 4L3 6v14l6-2 6 2 6-2V4l-6 2-6-2zM9 4v14M15 6v14" },
  { to: "/analytics", label: "Analytics", icon: "M4 20V10M10 20V4M16 20v-7M22 20H2" },
  { to: "/models", label: "Model performance", icon: "M12 3l8 4-8 4-8-4 8-4zM4 12l8 4 8-4M4 17l8 4 8-4" },
];

function Icon({ d }: { d: string }) {
  return (
    <svg viewBox="0 0 24 24" className="h-5 w-5 shrink-0" fill="none" stroke="currentColor" strokeWidth={1.8} strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      <path d={d} />
    </svg>
  );
}

function HealthDot() {
  const h = useAsync(() => api.health(), []);
  useInterval(h.reload, 30000, true);
  const ok = h.data?.status === "ok";
  const label = h.error ? "API offline" : !h.data ? "Checking API…" : ok ? "Model ready" : "No model loaded";
  const color = h.error ? "bg-red-500" : ok ? "bg-green-500" : "bg-amber-500";
  const version = h.data?.models?.segmentation?.version;
  return (
    <div className="rounded-lg bg-brand-900/40 p-3 text-xs text-brand-100" title={h.data?.models?.segmentation?.error ?? version ?? ""}>
      <div className="flex items-center gap-2">
        <span className={`h-2 w-2 rounded-full ${color}`} />
        {label}
      </div>
      {version && <div className="mt-1 truncate text-brand-200">{version}</div>}
    </div>
  );
}

export default function Layout() {
  const [open, setOpen] = useState(false);
  const link = ({ isActive }: { isActive: boolean }) =>
    `flex items-center gap-3 rounded-lg px-3 py-2 text-sm font-medium transition-colors ${
      isActive ? "bg-white/15 text-white" : "text-brand-100 hover:bg-white/10 hover:text-white"
    }`;

  const nav = (
    <nav className="flex flex-col gap-1">
      {NAV.map((n) => (
        <NavLink key={n.to} to={n.to} end={n.to === "/"} className={link} onClick={() => setOpen(false)}>
          <Icon d={n.icon} />
          {n.label}
        </NavLink>
      ))}
    </nav>
  );

  return (
    <div className="min-h-screen lg:flex">
      <aside className="hidden w-64 shrink-0 flex-col justify-between bg-brand-800 p-4 lg:flex lg:fixed lg:inset-y-0">
        <div>
          <Brand />
          <div className="mt-8">{nav}</div>
        </div>
        <HealthDot />
      </aside>

      <header className="flex items-center justify-between bg-brand-800 px-4 py-3 lg:hidden">
        <Brand />
        <button className="rounded-md p-2 text-white hover:bg-white/10" onClick={() => setOpen(!open)} aria-label="Menu" aria-expanded={open}>
          <Icon d={open ? "M6 6l12 12M18 6L6 18" : "M4 7h16M4 12h16M4 17h16"} />
        </button>
      </header>
      {open && <div className="space-y-4 bg-brand-800 px-4 pb-4 lg:hidden">{nav}<HealthDot /></div>}

      <main className="min-w-0 flex-1 px-4 py-6 sm:px-6 lg:ml-64 lg:px-10 lg:py-8">
        <Outlet />
      </main>
    </div>
  );
}

function Brand() {
  return (
    <div className="flex items-center gap-3">
      <img src="/favicon.svg" alt="" className="h-9 w-9" />
      <div>
        <div className="font-semibold leading-tight text-white">Samram AI</div>
        <div className="text-xs text-brand-200">សំរាម AI · litter monitoring</div>
      </div>
    </div>
  );
}
