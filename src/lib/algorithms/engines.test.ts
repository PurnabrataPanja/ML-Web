import { describe, expect, it } from "vitest";
import { algorithms } from "./definitions";
import type { AlgorithmDefinition, DataRow, PredictionResult, TrainResult, TrainingField } from "./types";

describe("algorithm training engines", () => {
  it.each(algorithms.map((definition) => [definition.name, definition] as const))(
    "trains and predicts with %s",
    async (_name, definition) => {
      const rows = definition.sampleRows.slice(0, 5);
      const trained = await definition.train(rows, "sample");
      const predictionInput = Object.fromEntries(
        definition.predictionFields.map((field) => [
          field.key,
          rows[0][field.key] ?? definition.sampleRows[0][field.key],
        ]),
      );
      const prediction = await definition.predict(trained.model, predictionInput);

      expect(trained.metrics.length).toBeGreaterThan(0);
      expect(trained.rowCount).toBe(5);
      expect(prediction.value).toBeTruthy();
    },
  );

  it.each(algorithms.map((definition) => [definition.slug, definition] as const))(
    "returns mathematically valid output and insight visuals for %s",
    async (slug, definition) => {
      const rows = definition.sampleRows.slice(0, 5);
      const trained = await definition.train(rows, "sample");

      expect(trained.modelSummary.title).toBeTruthy();
      expect(trained.modelSummary.description).toBeTruthy();
      expect(trained.modelSummary.insights.length).toBeGreaterThanOrEqual(2);
      expect(trained.visual?.title).toBeTruthy();
      expect(trained.visual?.description).toBeTruthy();

      for (const metric of trained.metrics) {
        expect(metric.label).toBeTruthy();
        expect(metric.value).toBeTruthy();
        expect(metric.value).not.toMatch(/NaN|undefined|Infinity/);
      }

      assertAlgorithmMath(slug, trained, rows);
    },
  );

  it.each(algorithms.map((definition) => [definition.slug, definition] as const))(
    "keeps prediction output tied to the current input for %s",
    async (_slug, definition) => {
      const rows = definition.sampleRows.slice(0, 5);
      const trained = await definition.train(rows, "sample");
      const input = predictionInputFromRow(definition, rows[0]);
      const prediction = await definition.predict(trained.model, input);
      const alternateRow =
        rows.find((row) =>
          definition.predictionFields.some((field) => row[field.key] !== input[field.key]),
        ) ?? rows[1];
      const detailText = prediction.details.join(" ");
      const referencedValue = definition.predictionFields
        .map((field) => String(input[field.key] ?? ""))
        .filter(Boolean)
        .find((value) => detailText.includes(value));

      expect(referencedValue).toBeTruthy();
      assertNoLeakedCodeOrInvalidNumbers(prediction);
      if (alternateRow) {
        const alternatePrediction = await definition.predict(
          trained.model,
          predictionInputFromRow(definition, alternateRow),
        );
        expect(visiblePredictionText(alternatePrediction)).not.toBe(
          visiblePredictionText(prediction),
        );
      }
    },
  );

  it("changes K-Means centroid evidence when the prediction input changes", async () => {
    const definition = algorithms.find((algorithm) => algorithm.slug === "k-means");
    if (!definition) {
      throw new Error("K-Means definition is missing");
    }

    const rows = definition.sampleRows.slice(0, 20);
    const trained = await definition.train(rows, "sample");
    const frequentVisitor = { age: 24, annualSpendK: 10, visitsPerMonth: 16 };
    const premiumVisitor = { age: 63, annualSpendK: 101, visitsPerMonth: 1 };
    const firstPrediction = await definition.predict(trained.model, frequentVisitor);
    const secondPrediction = await definition.predict(trained.model, premiumVisitor);

    expect(serializePrediction(firstPrediction)).not.toBe(serializePrediction(secondPrediction));
    expect(firstPrediction.value).toMatch(/Cluster \d: .+segment/);
    expect(firstPrediction.details.join(" ")).toContain("Your input");
    expect(firstPrediction.details.join(" ")).toContain("Nearest center");
  });
});

function assertAlgorithmMath(
  slug: string,
  trained: TrainResult,
  rows: DataRow[],
) {
  if (!trained.visual) {
    throw new Error(`${slug} did not return a visual`);
  }

  if (slug === "linear-regression") {
    const payload = trained.model.payload as {
      features: TrainingField[];
      weights: number[];
    };
    const first = rows[0];
    const manualPrediction = payload.features.reduce(
      (sum, field, index) =>
        sum + Number(first[field.key]) * payload.weights[index],
      payload.weights[payload.features.length],
    );
    const visualPrediction = Number(
      trained.visual.type === "regression"
        ? trained.visual.data[0].predicted
        : Number.NaN,
    );
    expect(visualPrediction).toBeCloseTo(roundForTest(manualPrediction), 2);
    return;
  }

  if (slug === "logistic-regression" || slug === "deep-learning") {
    expect(trained.visual.type).toBe("bars");
    if (trained.visual.type === "bars") {
      expect(trained.visual.referenceLine?.value).toBe(50);
      for (const row of trained.visual.data) {
        const probability = Number(row.probability);
        expect(probability).toBeGreaterThanOrEqual(0);
        expect(probability).toBeLessThanOrEqual(100);
      }
    }
    return;
  }

  if (slug === "decision-tree" || slug === "knn") {
    const visual = trained.visual;
    expect(visual.type).toBe("matrix");
    if (visual.type === "matrix") {
      const predictedColumns = visual.columns.filter(
        (column) => column !== "actual",
      );
      const total = visual.rows.reduce(
        (sum, row) =>
          sum +
          predictedColumns.reduce(
            (rowSum, column) => rowSum + Number(row[column] ?? 0),
            0,
          ),
        0,
      );
      expect(total).toBe(trained.rowCount);
    }
    return;
  }

  if (slug === "svm") {
    expect(trained.visual.type).toBe("bars");
    if (trained.visual.type === "bars") {
      expect(trained.visual.referenceLine?.value).toBe(0);
      for (const row of trained.visual.data) {
        expect(Number.isFinite(Number(row.margin))).toBe(true);
      }
    }
    return;
  }

  if (slug === "k-means") {
    expect(trained.visual.type).toBe("scatter");
    if (trained.visual.type === "scatter") {
      const clusters = new Set(
        trained.visual.data.map((row) => String(row.cluster)),
      );
      expect(clusters.size).toBeGreaterThanOrEqual(2);
      expect(clusters.size).toBeLessThanOrEqual(3);
    }
    return;
  }

  if (slug === "pca") {
    const payload = trained.model.payload as {
      components: number[][];
      explainedVariance: number[];
    };
    expect(vectorMagnitude(payload.components[0])).toBeCloseTo(1, 4);
    expect(vectorMagnitude(payload.components[1])).toBeCloseTo(1, 4);
    expect(Math.abs(dot(payload.components[0], payload.components[1]))).toBeLessThan(0.05);
    expect(payload.explainedVariance[0]).toBeGreaterThanOrEqual(0);
    expect(payload.explainedVariance[0] + payload.explainedVariance[1]).toBeLessThanOrEqual(1.001);
    return;
  }

  if (slug === "recommendation") {
    expect(trained.visual.type).toBe("matrix");
    if (trained.visual.type === "matrix") {
      for (const row of trained.visual.rows) {
        for (const column of trained.visual.columns.filter((value) => value !== "item")) {
          const similarity = Number(row[column]);
          expect(similarity).toBeGreaterThanOrEqual(-1);
          expect(similarity).toBeLessThanOrEqual(1);
        }
      }
    }
  }
}

function predictionInputFromRow(
  definition: AlgorithmDefinition,
  row: DataRow,
): DataRow {
  return Object.fromEntries(
    definition.predictionFields.map((field) => [field.key, row[field.key]]),
  );
}

function assertNoLeakedCodeOrInvalidNumbers(prediction: PredictionResult) {
  const text = visiblePredictionText(prediction);
  expect(text).not.toMatch(/NaN|undefined|Infinity|\{\"|function\s|\[object Object\]/);
}

function visiblePredictionText(prediction: PredictionResult): string {
  return [
    prediction.title,
    prediction.value,
    prediction.confidence,
    ...prediction.details,
  ].join(" ");
}

function serializePrediction(prediction: PredictionResult): string {
  return JSON.stringify({
    title: prediction.title,
    value: prediction.value,
    confidence: prediction.confidence,
    details: prediction.details,
  });
}

function roundForTest(value: number, digits = 2): number {
  const factor = 10 ** digits;
  return Math.round(value * factor) / factor;
}

function dot(a: number[], b: number[]): number {
  return a.reduce((sum, value, index) => sum + value * (b[index] ?? 0), 0);
}

function vectorMagnitude(vector: number[]): number {
  return Math.sqrt(vector.reduce((sum, value) => sum + value ** 2, 0));
}
