"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { VisualSpec } from "@/lib/algorithms";

interface ModelVisualProps {
  visual?: VisualSpec;
}

export function ModelVisual({ visual }: ModelVisualProps) {
  if (!visual) {
    return (
      <div className="flex min-h-72 items-center justify-center rounded-md border border-dashed border-zinc-300 bg-zinc-50 text-sm text-zinc-500">
        Train a model to render its visual summary.
      </div>
    );
  }

  if (visual.type === "matrix") {
    return (
      <div className="overflow-x-auto rounded-md border border-zinc-200 bg-white">
        <table className="w-full min-w-[520px] text-left text-sm">
          <thead className="bg-zinc-50 text-xs uppercase tracking-[0.12em] text-zinc-500">
            <tr>
              {visual.columns.map((column) => (
                <th className="px-4 py-3 font-semibold" key={column}>
                  {column}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {visual.rows.map((row, index) => (
              <tr className="border-t border-zinc-100" key={index}>
                {visual.columns.map((column) => (
                  <td className="px-4 py-3 text-zinc-700" key={column}>
                    {row[column]}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  }

  return (
    <div className="h-80 rounded-md border border-zinc-200 bg-white p-4 shadow-sm">
      <ResponsiveContainer height="100%" width="100%">
        {visual.type === "regression" ? (
          <LineChart data={visual.data}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey={visual.xKey} tick={{ fontSize: 12 }} />
            <YAxis tick={{ fontSize: 12 }} />
            <Tooltip />
            <Legend />
            <Line
              dataKey={visual.actualKey}
              name="Actual"
              stroke="#0f766e"
              strokeWidth={2}
              type="monotone"
            />
            <Line
              dataKey={visual.predictedKey}
              name="Predicted"
              stroke="#db2777"
              strokeWidth={2}
              type="monotone"
            />
          </LineChart>
        ) : visual.type === "scatter" ? (
          <ScatterChart>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey={visual.xKey} name={visual.xKey} tick={{ fontSize: 12 }} />
            <YAxis dataKey={visual.yKey} name={visual.yKey} tick={{ fontSize: 12 }} />
            <Tooltip cursor={{ strokeDasharray: "3 3" }} />
            <Legend />
            <Scatter data={visual.data} fill="#0891b2" name="Rows" />
          </ScatterChart>
        ) : (
          <BarChart data={visual.data}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey={visual.xKey} tick={{ fontSize: 12 }} />
            <YAxis tick={{ fontSize: 12 }} />
            <Tooltip />
            <Bar dataKey={visual.yKey} fill="#4f46e5" radius={[4, 4, 0, 0]} />
          </BarChart>
        )}
      </ResponsiveContainer>
    </div>
  );
}
