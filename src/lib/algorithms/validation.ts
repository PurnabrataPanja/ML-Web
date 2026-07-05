import type {
  AlgorithmDefinition,
  DataRow,
  EditableRow,
  ResolvedRows,
  SampleSize,
  TrainingField,
} from "./types";

const emptyValues = new Set(["", " ", "null", "undefined"]);

export class InputValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "InputValidationError";
  }
}

export function createBlankRows(
  definition: AlgorithmDefinition,
  sampleSize: SampleSize,
): EditableRow[] {
  return Array.from({ length: sampleSize }, () =>
    Object.fromEntries(definition.fields.map((field) => [field.key, ""])),
  );
}

export function hasAnyUserValue(rows: EditableRow[]): boolean {
  return rows.some((row) =>
    Object.values(row).some((value) => !emptyValues.has(String(value).trim())),
  );
}

export function resolveTrainingRows(
  definition: AlgorithmDefinition,
  editableRows: EditableRow[],
  sampleSize: SampleSize,
): ResolvedRows {
  if (!hasAnyUserValue(editableRows)) {
    return {
      rows: definition.sampleRows.slice(0, sampleSize),
      source: "sample",
      message: "Using bundled sample data because the table is blank.",
    };
  }

  const rows = editableRows.slice(0, sampleSize).map((row, index) =>
    parseRow(definition.fields, row, `Row ${index + 1}`),
  );

  return {
    rows,
    source: "user",
    message: "Using the data entered in the table.",
  };
}

export function resolveLearningRows(
  definition: AlgorithmDefinition,
  editableRows: EditableRow[],
  sampleSize: SampleSize,
): ResolvedRows {
  try {
    return resolveTrainingRows(definition, editableRows, sampleSize);
  } catch {
    return {
      rows: definition.sampleRows.slice(0, sampleSize),
      source: "sample",
      message:
        "Using bundled sample data here because the current table is incomplete.",
    };
  }
}

export function parsePredictionInput(
  fields: TrainingField[],
  input: EditableRow,
): DataRow {
  return parseRow(fields, input, "Prediction input");
}

function parseRow(
  fields: TrainingField[],
  row: EditableRow,
  label: string,
): DataRow {
  const parsed: DataRow = {};

  for (const field of fields) {
    const rawValue = String(row[field.key] ?? "").trim();

    if (emptyValues.has(rawValue)) {
      throw new InputValidationError(`${label}: ${field.label} is required.`);
    }

    if (field.type === "number") {
      const value = Number(rawValue);
      if (!Number.isFinite(value)) {
        throw new InputValidationError(
          `${label}: ${field.label} must be a valid number.`,
        );
      }
      if (field.min !== undefined && value < field.min) {
        throw new InputValidationError(
          `${label}: ${field.label} must be at least ${field.min}.`,
        );
      }
      if (field.max !== undefined && value > field.max) {
        throw new InputValidationError(
          `${label}: ${field.label} must be at most ${field.max}.`,
        );
      }
      parsed[field.key] = value;
      continue;
    }

    if (field.type === "category") {
      const match = field.options?.find(
        (option) => option.toLowerCase() === rawValue.toLowerCase(),
      );
      if (!match) {
        throw new InputValidationError(
          `${label}: ${field.label} must be one of ${field.options?.join(", ")}.`,
        );
      }
      parsed[field.key] = match;
      continue;
    }

    parsed[field.key] = rawValue;
  }

  return parsed;
}

export function toEditableRows(rows: DataRow[]): EditableRow[] {
  return rows.map((row) =>
    Object.fromEntries(
      Object.entries(row).map(([key, value]) => [key, String(value)]),
    ),
  );
}
