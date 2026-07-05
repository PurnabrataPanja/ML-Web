export type AlgorithmSlug =
  | "linear-regression"
  | "logistic-regression"
  | "decision-tree"
  | "svm"
  | "knn"
  | "k-means"
  | "pca"
  | "recommendation"
  | "deep-learning";

export type SampleSize = 5 | 10 | 20;

export type TaskType =
  | "regression"
  | "classification"
  | "clustering"
  | "dimensionality-reduction"
  | "recommendation";

export type FieldType = "number" | "category" | "text";

export type FieldRole =
  | "feature"
  | "target"
  | "user"
  | "item"
  | "rating";

export interface TrainingField {
  key: string;
  label: string;
  type: FieldType;
  role: FieldRole;
  description: string;
  unit?: string;
  min?: number;
  max?: number;
  step?: number;
  options?: string[];
}

export type DataRow = Record<string, string | number>;
export type EditableRow = Record<string, string>;

export interface ResolvedRows {
  rows: DataRow[];
  source: "user" | "sample";
  message: string;
}

export interface Metric {
  label: string;
  value: string;
  tone?: "neutral" | "good" | "warning";
}

interface VisualMetadata {
  title: string;
  description: string;
}

export type VisualSpec = VisualMetadata &
  (
    | {
      type: "regression";
      xKey: string;
      actualKey: string;
      predictedKey: string;
      data: Record<string, number | string>[];
    }
  | {
      type: "bars";
      xKey: string;
      yKey: string;
      referenceLine?: {
        label: string;
        value: number;
      };
      data: Record<string, number | string>[];
    }
  | {
      type: "scatter";
      xKey: string;
      yKey: string;
      groupKey: string;
      data: Record<string, number | string>[];
    }
  | {
      type: "matrix";
      columns: string[];
      rows: Record<string, number | string>[];
    }
  );

export interface TrainedModel {
  kind: AlgorithmSlug;
  payload: unknown;
  metadata: Record<string, unknown>;
}

export interface TrainResult {
  algorithmSlug: AlgorithmSlug;
  model: TrainedModel;
  source: "user" | "sample";
  rowCount: number;
  summary: string;
  modelSummary: {
    title: string;
    description: string;
    insights: string[];
  };
  metrics: Metric[];
  visual?: VisualSpec;
}

export interface PredictionResult {
  title: string;
  value: string;
  confidence?: string;
  details: string[];
}

export interface FormulaLine {
  label: string;
  latex: string;
}

export interface LearningSection {
  title: string;
  body: string;
  bullets?: string[];
}

export interface MathLearningSection {
  title: string;
  body: string;
  formulas?: FormulaLine[];
  bullets?: string[];
}

export interface ExplanationContext {
  rows: DataRow[];
  source: "user" | "sample";
  sampleSize: SampleSize;
  trainResult?: TrainResult;
}

export interface AlgorithmDefinition {
  slug: AlgorithmSlug;
  name: string;
  shortName: string;
  taskType: TaskType;
  summary: string;
  problem: string;
  accent: string;
  fields: TrainingField[];
  predictionFields: TrainingField[];
  targetField?: string;
  sampleRows: DataRow[];
  train(rows: DataRow[], source: "user" | "sample"): Promise<TrainResult>;
  predict(model: TrainedModel, input: DataRow): Promise<PredictionResult>;
  explain(context: ExplanationContext): LearningSection[];
  explainMath(context: ExplanationContext): MathLearningSection[];
}

export const SAMPLE_SIZES: SampleSize[] = [5, 10, 20];
