"use client";

import { BlockMath } from "react-katex";

interface MathBlockProps {
  label: string;
  latex: string;
}

export function MathBlock({ label, latex }: MathBlockProps) {
  return (
    <figure className="rounded-md border border-zinc-200 bg-white p-4 shadow-sm">
      <figcaption className="mb-2 text-xs font-semibold uppercase tracking-[0.16em] text-zinc-500">
        {label}
      </figcaption>
      <div className="overflow-x-auto text-zinc-950">
        <BlockMath math={latex} />
      </div>
    </figure>
  );
}
