import type { DataRow, TrainingField } from "./types";

export function round(value: number, digits = 2): number {
  const factor = 10 ** digits;
  return Math.round(value * factor) / factor;
}

export function formatNumber(value: number, digits = 2): string {
  return round(value, digits).toLocaleString("en", {
    maximumFractionDigits: digits,
  });
}

export function formatIndianCurrencyLakh(value: number, digits = 2): string {
  return `₹${round(value, digits).toLocaleString("en-IN", {
    maximumFractionDigits: digits,
  })} lakh`;
}

export function sigmoid(value: number): number {
  return 1 / (1 + Math.exp(-value));
}

export function numericFields(fields: TrainingField[]): TrainingField[] {
  return fields.filter((field) => field.type === "number");
}

export function featureFields(fields: TrainingField[]): TrainingField[] {
  return fields.filter((field) => field.role === "feature");
}

export function targetField(fields: TrainingField[]): TrainingField | undefined {
  return fields.find((field) => field.role === "target");
}

export function encodeValue(field: TrainingField, value: string | number): number {
  if (field.type === "number") {
    return Number(value);
  }

  const index = field.options?.indexOf(String(value)) ?? -1;
  return index < 0 ? 0 : index;
}

export function matrixFromRows(rows: DataRow[], fields: TrainingField[]): number[][] {
  return rows.map((row) => fields.map((field) => encodeValue(field, row[field.key])));
}

export function columnFromRows(rows: DataRow[], field: TrainingField): number[] {
  return rows.map((row) => encodeValue(field, row[field.key]));
}

export interface Scaler {
  means: number[];
  deviations: number[];
}

export function fitScaler(matrix: number[][]): Scaler {
  const columns = matrix[0]?.length ?? 0;
  const means = Array.from({ length: columns }, (_, column) => {
    const total = matrix.reduce((sum, row) => sum + row[column], 0);
    return total / Math.max(matrix.length, 1);
  });
  const deviations = Array.from({ length: columns }, (_, column) => {
    const variance =
      matrix.reduce((sum, row) => sum + (row[column] - means[column]) ** 2, 0) /
      Math.max(matrix.length, 1);
    return Math.sqrt(variance) || 1;
  });

  return { means, deviations };
}

export function scaleMatrix(matrix: number[][], scaler: Scaler): number[][] {
  return matrix.map((row) => scalePoint(row, scaler));
}

export function scalePoint(point: number[], scaler: Scaler): number[] {
  return point.map(
    (value, index) => (value - scaler.means[index]) / scaler.deviations[index],
  );
}

export function euclideanDistance(a: number[], b: number[]): number {
  return Math.sqrt(
    a.reduce((sum, value, index) => sum + (value - b[index]) ** 2, 0),
  );
}

export function mean(values: number[]): number {
  return values.reduce((sum, value) => sum + value, 0) / Math.max(values.length, 1);
}

export function mode(values: string[]): string {
  const counts = new Map<string, number>();
  for (const value of values) {
    counts.set(value, (counts.get(value) ?? 0) + 1);
  }
  return [...counts.entries()].sort((a, b) => b[1] - a[1])[0]?.[0] ?? "";
}

export function accuracy(actual: string[], predicted: string[]): number {
  const correct = actual.filter((value, index) => value === predicted[index]).length;
  return correct / Math.max(actual.length, 1);
}

export function rmse(actual: number[], predicted: number[]): number {
  const mse =
    actual.reduce((sum, value, index) => sum + (value - predicted[index]) ** 2, 0) /
    Math.max(actual.length, 1);
  return Math.sqrt(mse);
}

export function rSquared(actual: number[], predicted: number[]): number {
  const actualMean = mean(actual);
  const ssResidual = actual.reduce(
    (sum, value, index) => sum + (value - predicted[index]) ** 2,
    0,
  );
  const ssTotal = actual.reduce((sum, value) => sum + (value - actualMean) ** 2, 0);
  return ssTotal === 0 ? 1 : 1 - ssResidual / ssTotal;
}
