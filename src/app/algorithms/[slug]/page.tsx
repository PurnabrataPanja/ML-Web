import type { Metadata } from "next";
import { notFound } from "next/navigation";
import { AlgorithmWorkspace } from "@/components/algorithm-workspace";
import {
  getAlgorithm,
  getAlgorithmSlugs,
  type AlgorithmSlug,
} from "@/lib/algorithms";

interface AlgorithmPageProps {
  params: Promise<{ slug: AlgorithmSlug }>;
}

export function generateStaticParams() {
  return getAlgorithmSlugs().map((slug) => ({ slug }));
}

export async function generateMetadata({
  params,
}: AlgorithmPageProps): Promise<Metadata> {
  const { slug } = await params;
  const definition = getAlgorithm(slug);
  if (!definition) {
    return {
      title: "Algorithm not found",
    };
  }

  return {
    title: `${definition.name} | ML Playground`,
    description: definition.summary,
  };
}

export default async function AlgorithmPage({ params }: AlgorithmPageProps) {
  const { slug } = await params;
  const definition = getAlgorithm(slug);

  if (!definition) {
    notFound();
  }

  return <AlgorithmWorkspace slug={definition.slug} />;
}
