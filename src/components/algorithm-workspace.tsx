"use client";

import Link from "next/link";
import { useEffect, useMemo, useState } from "react";
import {
  ArrowLeft,
  BookOpen,
  Brain,
  Calculator,
  Database,
  Eraser,
  Play,
  RotateCcw,
  Sparkles,
} from "lucide-react";
import {
  createBlankRows,
  getAlgorithm,
  parsePredictionInput,
  resolveLearningRows,
  resolveTrainingRows,
  SAMPLE_SIZES,
  toEditableRows,
  type AlgorithmSlug,
  type AlgorithmDefinition,
  type DataRow,
  type EditableRow,
  type PredictionResult,
  type SampleSize,
  type TaskType,
  type TrainResult,
  type TrainingField,
} from "@/lib/algorithms";
import { MathBlock } from "./math-block";
import { ModelVisual } from "./model-visual";

type TabKey = "train" | "predict" | "learn";

interface AlgorithmWorkspaceProps {
  slug: AlgorithmSlug;
}

const tabs: Array<{ key: TabKey; label: string; icon: typeof Play }> = [
  { key: "train", label: "Train", icon: Database },
  { key: "predict", label: "Predict", icon: Play },
  { key: "learn", label: "Learn", icon: BookOpen },
];

const taskTypeLabels = {
  regression: "Regression",
  classification: "Classification",
  clustering: "Clustering",
  recommendation: "Recommendation",
  "dimensionality-reduction": "Dimension reduction",
} satisfies Record<TaskType, string>;

export function AlgorithmWorkspace({ slug }: AlgorithmWorkspaceProps) {
  const resolvedDefinition = getAlgorithm(slug);
  if (!resolvedDefinition) {
    throw new Error(`Unknown algorithm: ${slug}`);
  }
  const definition: AlgorithmDefinition = resolvedDefinition;

  const [sampleSize, setSampleSize] = useState<SampleSize>(5);
  const [rows, setRows] = useState<EditableRow[]>(() =>
    loadRows(definition, 5),
  );
  const [activeTab, setActiveTab] = useState<TabKey>("train");
  const [trainResult, setTrainResult] = useState<TrainResult | undefined>();
  const [predictionInput, setPredictionInput] = useState<EditableRow>(() =>
    predictionInputFromRow(definition),
  );
  const [prediction, setPrediction] = useState<PredictionResult | undefined>();
  const [error, setError] = useState<string | undefined>();
  const [status, setStatus] = useState<string | undefined>();
  const [isTraining, setIsTraining] = useState(false);
  const [isPredicting, setIsPredicting] = useState(false);

  const storageKey = storageKeyFor(definition, sampleSize);

  useEffect(() => {
    window.localStorage.setItem(storageKey, JSON.stringify(rows));
  }, [rows, storageKey]);

  const learningContext = useMemo(() => {
    const resolved = resolveLearningRows(definition, rows, sampleSize);
    return {
      rows: resolved.rows,
      source: resolved.source,
      sampleSize,
      trainResult,
    };
  }, [definition, rows, sampleSize, trainResult]);

  const learningSections = useMemo(
    () => definition.explain(learningContext),
    [definition, learningContext],
  );
  const mathSections = useMemo(
    () => definition.explainMath(learningContext),
    [definition, learningContext],
  );

  async function handleTrain() {
    setError(undefined);
    setStatus(undefined);
    setPrediction(undefined);
    setIsTraining(true);

    try {
      const resolved = resolveTrainingRows(definition, rows, sampleSize);
      const result = await definition.train(resolved.rows, resolved.source);
      setTrainResult(result);
      setPredictionInput(predictionInputFromRow(definition, resolved.rows[0]));
      setStatus(resolved.message);
      setActiveTab("predict");
    } catch (trainError) {
      setError(
        trainError instanceof Error
          ? trainError.message
          : "Training failed. Please check the table values.",
      );
    } finally {
      setIsTraining(false);
    }
  }

  async function handlePredict() {
    if (!trainResult) {
      setError("Train the model first, then run a prediction.");
      setActiveTab("train");
      return;
    }

    setError(undefined);
    setIsPredicting(true);

    try {
      const parsed = parsePredictionInput(
        definition.predictionFields,
        predictionInput,
      );
      const result = await definition.predict(trainResult.model, parsed);
      setPrediction(result);
    } catch (predictError) {
      setError(
        predictError instanceof Error
          ? predictError.message
          : "Prediction failed. Please check the input values.",
      );
    } finally {
      setIsPredicting(false);
    }
  }

  function updateCell(rowIndex: number, key: string, value: string) {
    setRows((currentRows) =>
      currentRows.map((row, index) =>
        index === rowIndex ? { ...row, [key]: value } : row,
      ),
    );
    setTrainResult(undefined);
    setPrediction(undefined);
  }

  function updatePrediction(key: string, value: string) {
    setPredictionInput((current) => ({ ...current, [key]: value }));
    setPrediction(undefined);
  }

  function changeSampleSize(size: SampleSize) {
    const nextRows = loadRows(definition, size);
    setSampleSize(size);
    setRows(nextRows);
    setPredictionInput(predictionInputFromRows(definition, nextRows, size));
    setTrainResult(undefined);
    setPrediction(undefined);
    setError(undefined);
    setStatus(undefined);
  }

  function fillSamples() {
    const sampleRows = definition.sampleRows.slice(0, sampleSize);
    setRows(toEditableRows(sampleRows));
    setPredictionInput(predictionInputFromRow(definition, sampleRows[0]));
    setTrainResult(undefined);
    setPrediction(undefined);
    setStatus("Filled the table with the bundled sample rows.");
  }

  function clearRows() {
    const blankRows = createBlankRows(definition, sampleSize);
    setRows(blankRows);
    setPredictionInput(predictionInputFromRow(definition));
    setTrainResult(undefined);
    setPrediction(undefined);
    setStatus("Cleared the table. Training now falls back to sample data.");
  }

  return (
    <main className="min-h-screen bg-[#f7f8fb] text-zinc-950">
      <section className="border-b border-zinc-200 bg-white">
        <div className="mx-auto flex w-full max-w-7xl flex-col gap-8 px-6 py-8">
          <Link
            className="inline-flex w-fit items-center gap-2 text-sm font-semibold text-teal-700 hover:text-teal-900"
            href="/"
          >
            <ArrowLeft aria-hidden="true" className="h-4 w-4" />
            All algorithms
          </Link>
          <div className="grid gap-6 lg:grid-cols-[1fr_auto] lg:items-end">
            <div>
              <p className="text-sm font-semibold uppercase tracking-[0.18em] text-zinc-500">
                {taskTypeLabels[definition.taskType]}
              </p>
              <h1 className="mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">
                {definition.name}
              </h1>
              <p className="mt-4 max-w-3xl text-lg leading-8 text-zinc-600">
                {definition.summary} {definition.problem}
              </p>
            </div>
            <div className="grid grid-cols-3 gap-2 rounded-md border border-zinc-200 bg-zinc-50 p-2">
              {SAMPLE_SIZES.map((size) => (
                <button
                  className={`h-11 rounded-md px-4 text-sm font-semibold transition ${
                    sampleSize === size
                      ? "bg-zinc-950 text-white shadow-sm"
                      : "text-zinc-600 hover:bg-white"
                  }`}
                  key={size}
                  onClick={() => changeSampleSize(size)}
                  type="button"
                >
                  {size} rows
                </button>
              ))}
            </div>
          </div>
        </div>
      </section>

      <section className="mx-auto grid w-full max-w-7xl gap-6 px-6 py-6 lg:grid-cols-[minmax(0,1fr)_380px]">
        <div className="space-y-6">
          <div className="flex flex-wrap gap-2 rounded-md border border-zinc-200 bg-white p-2 shadow-sm">
            {tabs.map((tab) => {
              const Icon = tab.icon;
              return (
                <button
                  className={`inline-flex h-11 items-center gap-2 rounded-md px-4 text-sm font-semibold transition ${
                    activeTab === tab.key
                      ? "bg-teal-700 text-white"
                      : "text-zinc-600 hover:bg-zinc-100"
                  }`}
                  key={tab.key}
                  onClick={() => setActiveTab(tab.key)}
                  type="button"
                >
                  <Icon aria-hidden="true" className="h-4 w-4" />
                  {tab.label}
                </button>
              );
            })}
          </div>

          {error ? (
            <div className="rounded-md border border-rose-200 bg-rose-50 px-4 py-3 text-sm font-medium text-rose-800">
              {error}
            </div>
          ) : null}
          {status ? (
            <div className="rounded-md border border-teal-200 bg-teal-50 px-4 py-3 text-sm font-medium text-teal-800">
              {status}
            </div>
          ) : null}

          {activeTab === "train" ? (
            <TrainPanel
              definition={definition}
              isTraining={isTraining}
              onCellChange={updateCell}
              onClear={clearRows}
              onFillSamples={fillSamples}
              onTrain={handleTrain}
              rows={rows}
              sampleSize={sampleSize}
            />
          ) : null}

          {activeTab === "predict" ? (
            <PredictPanel
              definition={definition}
              isPredicting={isPredicting}
              onPredict={handlePredict}
              onPredictionChange={updatePrediction}
              prediction={prediction}
              predictionInput={predictionInput}
              trainResult={trainResult}
            />
          ) : null}

          {activeTab === "learn" ? (
            <LearningPanel
              mathSections={mathSections}
              sections={learningSections}
            />
          ) : null}
        </div>

        <aside className="space-y-6">
          <ModelSummaryCard definition={definition} trainResult={trainResult} />
          <ModelVisual visual={trainResult?.visual} />
        </aside>
      </section>
    </main>
  );
}

function ModelSummaryCard({
  definition,
  trainResult,
}: {
  definition: AlgorithmDefinition;
  trainResult?: TrainResult;
}) {
  const subtitle = trainResult
    ? `${trainResult.rowCount} ${trainResult.source} rows`
    : `${taskTypeLabels[definition.taskType]} model`;

  return (
    <section className="rounded-lg border border-zinc-200 bg-white p-5 shadow-sm">
      <div className="flex items-center gap-3">
        <div className="rounded-md bg-zinc-950 p-2 text-white">
          <Brain aria-hidden="true" className="h-5 w-5" />
        </div>
        <div>
          <p className="text-xs font-semibold uppercase tracking-[0.16em] text-teal-700">
            Model summary
          </p>
          <h2 className="mt-1 font-semibold">
            {trainResult?.modelSummary.title ?? `${definition.shortName} model`}
          </h2>
          <p className="text-sm text-zinc-500">{subtitle}</p>
        </div>
      </div>

      <p className="mt-5 text-sm leading-6 text-zinc-600">
        {trainResult?.modelSummary.description ??
          `${definition.name} will train locally on your editable rows. Blank tables use this algorithm's bundled sample data.`}
      </p>

      {trainResult ? (
        <>
          <div className="mt-5 grid gap-3">
            {trainResult.metrics.map((metric) => (
              <div
                className="flex items-center justify-between rounded-md bg-zinc-50 px-3 py-2"
                key={metric.label}
              >
                <span className="text-sm text-zinc-600">{metric.label}</span>
                <strong className={`text-sm ${metricToneClass(metric.tone)}`}>
                  {metric.value}
                </strong>
              </div>
            ))}
          </div>
          <ul className="mt-5 grid gap-2 text-sm leading-6 text-zinc-700">
            {trainResult.modelSummary.insights.map((insight) => (
              <li className="rounded-md border border-zinc-100 bg-white px-3 py-2" key={insight}>
                {insight}
              </li>
            ))}
          </ul>
        </>
      ) : (
        <div className="mt-5 rounded-md bg-zinc-50 px-3 py-2 text-sm leading-6 text-zinc-600">
          Train with your data or leave the table blank to use sample rows.
        </div>
      )}
    </section>
  );
}

function metricToneClass(tone?: TrainResult["metrics"][number]["tone"]): string {
  if (tone === "good") return "text-teal-700";
  if (tone === "warning") return "text-amber-700";
  return "text-zinc-950";
}

interface TrainPanelProps {
  definition: AlgorithmDefinition;
  rows: EditableRow[];
  sampleSize: SampleSize;
  isTraining: boolean;
  onCellChange(rowIndex: number, key: string, value: string): void;
  onTrain(): void;
  onFillSamples(): void;
  onClear(): void;
}

function TrainPanel({
  definition,
  rows,
  sampleSize,
  isTraining,
  onCellChange,
  onTrain,
  onFillSamples,
  onClear,
}: TrainPanelProps) {
  return (
    <div className="rounded-lg border border-zinc-200 bg-white shadow-sm">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-200 px-5 py-4">
        <div>
          <h2 className="text-lg font-semibold">Training samples</h2>
          <p className="text-sm text-zinc-500">
            {sampleSize} editable rows with sample placeholders.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <button
            className="inline-flex h-10 items-center gap-2 rounded-md border border-zinc-200 px-3 text-sm font-semibold text-zinc-700 hover:bg-zinc-50"
            onClick={onFillSamples}
            type="button"
          >
            <Sparkles aria-hidden="true" className="h-4 w-4" />
            Fill samples
          </button>
          <button
            className="inline-flex h-10 items-center gap-2 rounded-md border border-zinc-200 px-3 text-sm font-semibold text-zinc-700 hover:bg-zinc-50"
            onClick={onClear}
            type="button"
          >
            <Eraser aria-hidden="true" className="h-4 w-4" />
            Clear
          </button>
          <button
            className="inline-flex h-10 items-center gap-2 rounded-md bg-teal-700 px-4 text-sm font-semibold text-white hover:bg-teal-800 disabled:cursor-not-allowed disabled:bg-zinc-400"
            disabled={isTraining}
            onClick={onTrain}
            type="button"
          >
            <Play aria-hidden="true" className="h-4 w-4" />
            {isTraining ? "Training" : "Train model"}
          </button>
        </div>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[780px] text-left text-sm">
          <thead className="bg-zinc-50 text-xs uppercase tracking-[0.12em] text-zinc-500">
            <tr>
              <th className="w-16 px-4 py-3 font-semibold">#</th>
              {definition.fields.map((field) => (
                <th className="px-4 py-3 font-semibold" key={field.key}>
                  {field.label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, rowIndex) => (
              <tr className="border-t border-zinc-100" key={rowIndex}>
                <td className="px-4 py-3 text-zinc-500">{rowIndex + 1}</td>
                {definition.fields.map((field) => (
                  <td className="px-4 py-3" key={field.key}>
                    <FieldInput
                      field={field}
                      onChange={(value) => onCellChange(rowIndex, field.key, value)}
                      placeholder={String(
                        definition.sampleRows[rowIndex]?.[field.key] ?? "",
                      )}
                      value={row[field.key] ?? ""}
                    />
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

interface PredictPanelProps {
  definition: AlgorithmDefinition;
  predictionInput: EditableRow;
  prediction?: PredictionResult;
  trainResult?: TrainResult;
  isPredicting: boolean;
  onPredictionChange(key: string, value: string): void;
  onPredict(): void;
}

function PredictPanel({
  definition,
  predictionInput,
  prediction,
  trainResult,
  isPredicting,
  onPredictionChange,
  onPredict,
}: PredictPanelProps) {
  return (
    <div className="grid gap-6 lg:grid-cols-[0.8fr_1.2fr]">
      <div className="rounded-lg border border-zinc-200 bg-white p-5 shadow-sm">
        <div className="flex items-center justify-between gap-3">
          <h2 className="text-lg font-semibold">Prediction input</h2>
          <button
            className="inline-flex h-10 items-center gap-2 rounded-md bg-teal-700 px-4 text-sm font-semibold text-white hover:bg-teal-800 disabled:cursor-not-allowed disabled:bg-zinc-400"
            disabled={!trainResult || isPredicting}
            onClick={onPredict}
            type="button"
          >
            <Play aria-hidden="true" className="h-4 w-4" />
            {isPredicting ? "Predicting" : "Predict"}
          </button>
        </div>
        <div className="mt-5 grid gap-4">
          {definition.predictionFields.map((field) => (
            <label className="grid gap-2" key={field.key}>
              <span className="text-sm font-semibold text-zinc-700">
                {field.label}
              </span>
              <FieldInput
                field={field}
                onChange={(value) => onPredictionChange(field.key, value)}
                placeholder={String(definition.sampleRows[0]?.[field.key] ?? "")}
                value={predictionInput[field.key] ?? ""}
              />
            </label>
          ))}
        </div>
      </div>

      <div className="rounded-lg border border-zinc-200 bg-white p-5 shadow-sm">
        {prediction ? (
          <div>
            <p className="text-sm font-semibold uppercase tracking-[0.18em] text-teal-700">
              {prediction.title}
            </p>
            <h2 className="mt-3 text-4xl font-semibold tracking-tight">
              {prediction.value}
            </h2>
            {prediction.confidence ? (
              <p className="mt-2 text-sm font-semibold text-zinc-600">
                {prediction.confidence}
              </p>
            ) : null}
            <ul className="mt-5 grid gap-2 text-sm leading-6 text-zinc-600">
              {prediction.details.map((detail) => (
                <li className="rounded-md bg-zinc-50 px-3 py-2" key={detail}>
                  {detail}
                </li>
              ))}
            </ul>
          </div>
        ) : (
          <div className="flex min-h-72 flex-col items-center justify-center text-center">
            <RotateCcw aria-hidden="true" className="h-8 w-8 text-zinc-400" />
            <h2 className="mt-4 text-xl font-semibold">Prediction result</h2>
            <p className="mt-2 max-w-sm text-sm leading-6 text-zinc-600">
              Train the model, then run this input through the learned model.
            </p>
          </div>
        )}
      </div>
    </div>
  );
}

function LearningPanel({
  sections,
  mathSections,
}: {
  sections: ReturnType<AlgorithmDefinition["explain"]>;
  mathSections: ReturnType<AlgorithmDefinition["explainMath"]>;
}) {
  return (
    <div className="grid gap-4">
      <section className="rounded-lg border border-zinc-200 bg-white p-5 shadow-sm">
        <div className="flex items-center gap-3">
          <div className="rounded-md bg-teal-700 p-2 text-white">
            <BookOpen aria-hidden="true" className="h-5 w-5" />
          </div>
          <div>
            <h2 className="text-xl font-semibold">Beginner explanation</h2>
            <p className="text-sm text-zinc-500">
              Plain-language walkthrough using the active dataset.
            </p>
          </div>
        </div>
      </section>
      {sections.map((section) => (
        <section
          className="rounded-lg border border-zinc-200 bg-white p-5 shadow-sm"
          key={section.title}
        >
          <h2 className="text-xl font-semibold">{section.title}</h2>
          <p className="mt-3 leading-7 text-zinc-600">{section.body}</p>
          {section.bullets ? (
            <ul className="mt-4 grid gap-2 text-sm leading-6 text-zinc-700">
              {section.bullets.map((bullet) => (
                <li className="rounded-md bg-zinc-50 px-3 py-2" key={bullet}>
                  {bullet}
                </li>
              ))}
            </ul>
          ) : null}
        </section>
      ))}
      <section className="rounded-lg border border-zinc-200 bg-zinc-950 p-5 text-white shadow-sm">
        <div className="flex items-center gap-3">
          <div className="rounded-md bg-white/10 p-2 text-white">
            <Calculator aria-hidden="true" className="h-5 w-5" />
          </div>
          <div>
            <h2 className="text-xl font-semibold">Learn more: mathematical model</h2>
            <p className="text-sm text-zinc-300">
              Formulas and active-row substitutions are shown below.
            </p>
          </div>
        </div>
      </section>
      <MathPanel sections={mathSections} />
    </div>
  );
}

function MathPanel({ sections }: { sections: ReturnType<AlgorithmDefinition["explainMath"]> }) {
  return (
    <div className="grid gap-4">
      {sections.map((section) => (
        <section
          className="rounded-lg border border-zinc-200 bg-white p-5 shadow-sm"
          key={section.title}
        >
          <h2 className="text-xl font-semibold">{section.title}</h2>
          <p className="mt-3 leading-7 text-zinc-600">{section.body}</p>
          {section.formulas ? (
            <div className="mt-4 grid gap-3">
              {section.formulas.map((formula) => (
                <MathBlock
                  key={`${section.title}-${formula.label}`}
                  label={formula.label}
                  latex={formula.latex}
                />
              ))}
            </div>
          ) : null}
          {section.bullets ? (
            <ul className="mt-4 grid gap-2 text-sm leading-6 text-zinc-700">
              {section.bullets.map((bullet) => (
                <li className="rounded-md bg-zinc-50 px-3 py-2" key={bullet}>
                  {bullet}
                </li>
              ))}
            </ul>
          ) : null}
        </section>
      ))}
    </div>
  );
}

function storageKeyFor(
  definition: AlgorithmDefinition,
  sampleSize: SampleSize,
): string {
  return `ml-playground:${definition.slug}:${sampleSize}`;
}

function loadRows(
  definition: AlgorithmDefinition,
  sampleSize: SampleSize,
): EditableRow[] {
  if (typeof window === "undefined") {
    return createBlankRows(definition, sampleSize);
  }

  const key = storageKeyFor(definition, sampleSize);
  const saved = window.localStorage.getItem(key);
  if (!saved) {
    return createBlankRows(definition, sampleSize);
  }

  try {
    return JSON.parse(saved) as EditableRow[];
  } catch {
    window.localStorage.removeItem(key);
    return createBlankRows(definition, sampleSize);
  }
}

function predictionInputFromRows(
  definition: AlgorithmDefinition,
  rows: EditableRow[],
  sampleSize: SampleSize,
): EditableRow {
  const resolved = resolveLearningRows(definition, rows, sampleSize);
  return predictionInputFromRow(definition, resolved.rows[0]);
}

function predictionInputFromRow(
  definition: AlgorithmDefinition,
  row: DataRow = definition.sampleRows[0] ?? {},
): EditableRow {
  return Object.fromEntries(
    definition.predictionFields.map((field) => [
      field.key,
      String(row[field.key] ?? ""),
    ]),
  );
}

interface FieldInputProps {
  field: TrainingField;
  value: string;
  placeholder: string;
  onChange(value: string): void;
}

function FieldInput({ field, value, placeholder, onChange }: FieldInputProps) {
  const className =
    "h-11 w-full rounded-md border border-zinc-200 bg-white px-3 text-sm text-zinc-900 outline-none transition placeholder:text-zinc-400 focus:border-teal-600 focus:ring-2 focus:ring-teal-100";

  if (field.type === "category") {
    return (
      <select
        className={className}
        onChange={(event) => onChange(event.target.value)}
        value={value}
      >
        <option value="">Sample: {placeholder}</option>
        {field.options?.map((option) => (
          <option key={option} value={option}>
            {option}
          </option>
        ))}
      </select>
    );
  }

  return (
    <input
      className={className}
      max={field.max}
      min={field.min}
      onChange={(event) => onChange(event.target.value)}
      placeholder={placeholder}
      step={field.step ?? (field.type === "number" ? "any" : undefined)}
      type={field.type === "number" ? "number" : "text"}
      value={value}
    />
  );
}
