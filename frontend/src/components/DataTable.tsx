import type { Row } from "../types/api";
import { fmtNumber } from "../utils/format";

/** Simple table for metric rows read from the experiment CSV files. */
export default function DataTable({ rows, columns, transpose = false }: { rows: Row[]; columns?: string[]; transpose?: boolean }) {
  if (!rows.length) return <p className="text-sm text-slate-500">No rows.</p>;
  const cols = (columns ?? Object.keys(rows[0])).filter((c) => rows.some((r) => r[c] !== null && r[c] !== undefined));
  if (transpose) {
    return (
      <div className="overflow-x-auto">
        <table className="w-full text-left text-sm">
          <thead className="border-b border-slate-200 text-xs text-slate-500">
            <tr>
              <th className="py-2 pr-4">metric</th>
              {rows.map((r, i) => (
                <th key={i} className="py-2 pr-4 font-mono">{String(r.run ?? i)}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {cols.filter((c) => c !== "run").map((c) => (
              <tr key={c} className="border-b border-slate-100">
                <td className="py-1.5 pr-4 text-slate-500">{c}</td>
                {rows.map((r, i) => (
                  <td key={i} className="py-1.5 pr-4 tabular-nums">{fmtNumber(r[c] as number | string | null)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  }
  return (
    <div className="max-h-96 overflow-auto">
      <table className="w-full text-left text-sm">
        <thead className="sticky top-0 border-b border-slate-200 bg-white text-xs text-slate-500">
          <tr>
            {cols.map((c) => (
              <th key={c} className="whitespace-nowrap py-2 pr-4">{c}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i} className="border-b border-slate-100">
              {cols.map((c) => (
                <td key={c} className="whitespace-nowrap py-1.5 pr-4 tabular-nums">{fmtNumber(r[c] as number | string | null)}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
