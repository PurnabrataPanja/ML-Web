export default function Home() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <main className="mx-auto flex min-h-screen w-full max-w-6xl flex-col justify-center px-6 py-16">
        <p className="text-sm font-semibold uppercase tracking-[0.18em] text-teal-700">
          Browser-only ML learning lab
        </p>
        <h1 className="mt-4 max-w-3xl text-4xl font-semibold tracking-tight text-zinc-950 sm:text-6xl">
          Train small models, then learn exactly how they think.
        </h1>
        <p className="mt-5 max-w-2xl text-lg leading-8 text-zinc-650">
          The full algorithm catalog, editable samples, prediction tools, and
          learning sections will live here.
        </p>
      </main>
    </div>
  );
}
