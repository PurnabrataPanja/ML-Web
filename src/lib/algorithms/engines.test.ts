import { describe, expect, it } from "vitest";
import { algorithms } from "./definitions";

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
});
