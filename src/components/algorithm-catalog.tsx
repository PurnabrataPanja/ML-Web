import Link from "next/link";
import {
  Binary,
  BrainCircuit,
  ChartNoAxesCombined,
  CircleDot,
  GitFork,
  Network,
  Sparkles,
  Waypoints,
} from "lucide-react";
import { algorithmCatalog } from "@/lib/algorithms";
import type { AlgorithmSlug } from "@/lib/algorithms";

const iconMap = {
  "linear-regression": ChartNoAxesCombined,
  "logistic-regression": Binary,
  "decision-tree": GitFork,
  svm: Waypoints,
  knn: CircleDot,
  "k-means": Sparkles,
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
  violet: "border-violet-200 bg-violet-50 text-violet-800",
  slate: "border-slate-200 bg-slate-50 text-slate-800",
};

export function AlgorithmCatalog() {
  return (
    <main className="min-h-screen bg-[linear-gradient(180deg,#f8fafc_0%,#eef6f5_52%,#f7f8fb_100%)] text-zinc-950">
      <section className="mx-auto grid w-full max-w-7xl gap-10 px-6 py-10 lg:grid-cols-[0.82fr_1.18fr] lg:py-16">
        <div className="flex flex-col justify-center">
          <p className="text-sm font-semibold uppercase tracking-[0.2em] text-teal-700">
            ML Playground
          </p>
          <h1 className="mt-4 max-w-3xl text-4xl font-semibold tracking-tight sm:text-6xl">
            Learn algorithms by training them yourself.
          </h1>
          <p className="mt-5 max-w-2xl text-lg leading-8 text-zinc-600">
            Pick a model, enter 5, 10, or 20 rows, train in the browser, run a
            prediction, then open the beginner explanation or the math deep dive.
          </p>
          <div className="mt-8 grid max-w-xl grid-cols-3 gap-3 text-sm">
            <div className="rounded-md border border-zinc-200 bg-white p-4 shadow-sm">
              <strong className="block text-2xl">8</strong>
              <span className="text-zinc-600">Algorithms</span>
            </div>
            <div className="rounded-md border border-zinc-200 bg-white p-4 shadow-sm">
              <strong className="block text-2xl">0</strong>
              <span className="text-zinc-600">Logins</span>
            </div>
            <div className="rounded-md border border-zinc-200 bg-white p-4 shadow-sm">
              <strong className="block text-2xl">100%</strong>
              <span className="text-zinc-600">Browser</span>
            </div>
          </div>
        </div>

        <div className="grid gap-4 sm:grid-cols-2">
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
                    {algorithm.taskType}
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
      </section>
    </main>
  );
}
