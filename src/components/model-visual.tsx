"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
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

const chartColors = [
  "#0f766e",
  "#4f46e5",
  "#db2777",
  "#d97706",
  "#0891b2",
  "#65a30d",
];

export function ModelVisual({ visual }: ModelVisualProps) {
  if (!visual) {
    return (
      <section className="rounded-lg border border-zinc-200 bg-white p-5 shadow-sm">
        <h2 className="font-semibold">Training graph</h2>
        <div className="mt-4 flex min-h-72 items-center justify-center rounded-md border border-dashed border-zinc-300 bg-zinc-50 text-sm text-zinc-500">
          Train a model to render its visual summary.
        </div>
      </section>
    );
  }

  if (visual.type === "matrix") {
    return (
      <section className="rounded-lg border border-zinc-200 bg-white p-5 shadow-sm">
        <VisualHeader visual={visual} />
        <div className="mt-4 overflow-x-auto rounded-md border border-zinc-200">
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
      </section>
    );
  }

  return (
    <section className="rounded-lg border border-zinc-200 bg-white p-5 shadow-sm">
      <VisualHeader visual={visual} />
      <div className="mt-4 h-80 rounded-md border border-zinc-200 bg-white p-4">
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
              {scatterGroups(visual).map((group, index) => (
                <Scatter
                  data={group.data}
                  fill={chartColors[index % chartColors.length]}
                  key={group.name}
                  name={group.name}
                />
              ))}
            </ScatterChart>
          ) : (
            <BarChart data={visual.data}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey={visual.xKey} tick={{ fontSize: 12 }} />
              <YAxis tick={{ fontSize: 12 }} />
              <Tooltip />
              {visual.referenceLine ? (
                <ReferenceLine
                  ifOverflow="extendDomain"
                  label={visual.referenceLine.label}
                  stroke="#0f172a"
                  strokeDasharray="4 4"
                  y={visual.referenceLine.value}
                />
              ) : null}
              <Bar dataKey={visual.yKey} fill="#4f46e5" radius={[4, 4, 0, 0]} />
            </BarChart>
          )}
        </ResponsiveContainer>
      </div>
    </section>
  );
}

function scatterGroups(visual: Extract<VisualSpec, { type: "scatter" }>) {
  const groups = new Map<string, Record<string, number | string>[]>();
  for (const row of visual.data) {
    const group = String(row[visual.groupKey] ?? "Rows");
    groups.set(group, [...(groups.get(group) ?? []), row]);
  }

  return [...groups.entries()].map(([name, data]) => ({ name, data }));
}

function VisualHeader({ visual }: { visual: VisualSpec }) {
  return (
    <div>
      <h2 className="font-semibold">{visual.title}</h2>
      <p className="mt-1 text-sm leading-6 text-zinc-600">
        {visual.description}
      </p>
    </div>
  );
}
