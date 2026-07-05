import Link from "next/link";
import {
  Binary,
  BrainCircuit,
  ChartNoAxesCombined,
  CircleDot,
  GitFork,
  Network,
  ScanLine,
  Sparkles,
  Waypoints,
} from "lucide-react";
import { algorithmCatalog } from "@/lib/algorithms";
import type { AlgorithmSlug, TaskType } from "@/lib/algorithms";

const iconMap = {
  "linear-regression": ChartNoAxesCombined,
  "logistic-regression": Binary,
  "decision-tree": GitFork,
  svm: Waypoints,
  knn: CircleDot,
  "k-means": Sparkles,
  pca: ScanLine,
  recommendation: Network,
  "deep-learning": BrainCircuit,
} satisfies Record<AlgorithmSlug, typeof ChartNoAxesCombined>;

const accentMap = {
  teal: "border-teal-200 bg-teal-50 text-teal-800",
  indigo: "border-indigo-200 bg-indigo-50 text-indigo-800",
  amber: "border-amber-200 bg-amber-50 text-amber-800",
  rose: "border-rose-200 bg-rose-50 text-rose-800",
  emerald: "border-emerald-200 bg-emerald-50 text-emerald-800",
  cyan: "border-cyan-200 bg-cyan-50 text-cyan-800",
  sky: "border-sky-200 bg-sky-50 text-sky-800",
  violet: "border-violet-200 bg-violet-50 text-violet-800",
  slate: "border-slate-200 bg-slate-50 text-slate-800",
};

const taskTypeLabels = {
  regression: "regression",
  classification: "classification",
  clustering: "clustering",
  recommendation: "recommendation",
  "dimensionality-reduction": "reduction",
} satisfies Record<TaskType, string>;

export function AlgorithmCatalog() {
  return (
    <main className="min-h-screen bg-[#f6f8fb] text-zinc-950">
      <header className="border-b border-zinc-200 bg-white">
        <div className="mx-auto flex w-full max-w-7xl items-center justify-between gap-4 px-6 py-4">
          <div>
            <p className="text-sm font-semibold uppercase tracking-[0.18em] text-teal-700">
              ML Playground
            </p>
            <p className="mt-1 text-sm text-zinc-500">
              Browser-only algorithm workspaces
            </p>
          </div>
          <span className="rounded-md border border-teal-200 bg-teal-50 px-3 py-2 text-sm font-semibold text-teal-800">
            No login required
          </span>
        </div>
      </header>

      <section className="mx-auto grid w-full max-w-7xl gap-6 px-6 py-6 lg:grid-cols-[320px_minmax(0,1fr)]">
        <aside className="self-start rounded-lg border border-zinc-200 bg-white p-5 shadow-sm lg:sticky lg:top-6">
          <p className="text-xs font-semibold uppercase tracking-[0.16em] text-zinc-500">
            Learning dashboard
          </p>
          <h1 className="mt-3 text-3xl font-semibold tracking-tight">
            Learn algorithms by training them yourself.
          </h1>
          <p className="mt-4 text-base leading-7 text-zinc-600">
            Choose a model, edit a tiny dataset, train locally, predict, and
            study the math in the same workspace.
          </p>
          <div className="mt-5 grid gap-2 text-sm">
            <div className="flex items-center justify-between rounded-md bg-zinc-50 px-3 py-2">
              <span className="text-zinc-600">Algorithms</span>
              <strong>{algorithmCatalog.length}</strong>
            </div>
            <div className="flex items-center justify-between rounded-md bg-zinc-50 px-3 py-2">
              <span className="text-zinc-600">Sample sizes</span>
              <strong>5 / 10 / 20</strong>
            </div>
            <div className="flex items-center justify-between rounded-md bg-zinc-50 px-3 py-2">
              <span className="text-zinc-600">Data storage</span>
              <strong>Local only</strong>
            </div>
          </div>
        </aside>

        <div>
          <div className="mb-4 flex flex-wrap items-end justify-between gap-3">
            <div>
              <h2 className="text-2xl font-semibold tracking-tight">
                Algorithm catalog
              </h2>
              <p className="mt-1 text-sm text-zinc-600">
                Pick one workspace and start training.
              </p>
            </div>
          </div>

          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
          {algorithmCatalog.map((algorithm) => {
            const Icon = iconMap[algorithm.slug];
            const accent =
              accentMap[algorithm.accent as keyof typeof accentMap] ?? accentMap.teal;
            return (
              <Link
                className="group rounded-lg border border-zinc-200 bg-white p-5 shadow-sm transition hover:-translate-y-0.5 hover:border-zinc-300 hover:shadow-md focus:outline-none focus:ring-2 focus:ring-teal-600"
                href={`/algorithms/${algorithm.slug}`}
                key={algorithm.slug}
              >
                <div className="flex items-start justify-between gap-4">
                  <div className={`rounded-md border p-3 ${accent}`}>
                    <Icon aria-hidden="true" className="h-5 w-5" />
                  </div>
                  <span className="rounded-full bg-zinc-100 px-3 py-1 text-xs font-medium text-zinc-600">
                    {taskTypeLabels[algorithm.taskType]}
                  </span>
                </div>
                <h2 className="mt-5 text-xl font-semibold tracking-tight">
                  {algorithm.name}
                </h2>
                <p className="mt-2 text-sm leading-6 text-zinc-600">
                  {algorithm.problem}
                </p>
                <p className="mt-4 text-sm font-semibold text-teal-700">
                  Open workspace
                </p>
              </Link>
            );
          })}
          </div>
        </div>
      </section>
    </main>
  );
}
