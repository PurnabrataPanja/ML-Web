import { describe, expect, it } from "vitest";
import {
  createBlankRows,
  getAlgorithm,
  resolveLearningRows,
  resolveTrainingRows,
  toEditableRows,
} from "./index";

describe("training row validation", () => {
  const definition = getAlgorithm("linear-regression");

  if (!definition) {
    throw new Error("Missing linear regression definition");
  }

  it("uses sample rows when the editable table is blank", () => {
    const rows = createBlankRows(definition, 5);
    const resolved = resolveTrainingRows(definition, rows, 5);

    expect(resolved.source).toBe("sample");
    expect(resolved.rows).toHaveLength(5);
    expect(resolved.rows[0].squareFeet).toBe(850);
  });

  it("requires complete user rows after editing starts", () => {
    const rows = createBlankRows(definition, 5);
    rows[0].squareFeet = "1200";

    expect(() => resolveTrainingRows(definition, rows, 5)).toThrow(
      /Bedrooms is required/,
    );
  });

  it("uses valid entered rows instead of placeholders", () => {
    const rows = toEditableRows(definition.sampleRows.slice(0, 5));
    const resolved = resolveTrainingRows(definition, rows, 5);

    expect(resolved.source).toBe("user");
    expect(resolved.rows[4].priceK).toBe(385);
  });

  it("falls back to sample rows for learning when current rows are incomplete", () => {
    const rows = createBlankRows(definition, 5);
    rows[0].squareFeet = "1200";
    const resolved = resolveLearningRows(definition, rows, 5);

    expect(resolved.source).toBe("sample");
  });
});
