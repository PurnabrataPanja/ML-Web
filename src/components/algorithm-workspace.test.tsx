import { cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AlgorithmCatalog } from "./algorithm-catalog";
import { AlgorithmWorkspace } from "./algorithm-workspace";

beforeEach(() => {
  window.localStorage.clear();
});

afterEach(() => {
  cleanup();
});

describe("algorithm catalog", () => {
  it("renders all algorithm links", () => {
    render(<AlgorithmCatalog />);

    expect(screen.getByRole("heading", { name: /learn algorithms/i })).toBeInTheDocument();
    expect(screen.getAllByText(/open workspace/i)).toHaveLength(9);
  });
});

describe("algorithm workspace", () => {
  it("shows math deep-dive inside the Learn tab", async () => {
    const user = userEvent.setup();
    render(<AlgorithmWorkspace slug="linear-regression" />);

    expect(
      screen.queryByRole("button", { name: /learn more/i }),
    ).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /learn/i }));

    expect(screen.getByText(/learn more: mathematical model/i)).toBeInTheDocument();
    expect(screen.getByText(/hypothesis and loss/i)).toBeInTheDocument();
    expect(screen.getAllByText(/mean squared error/i).length).toBeGreaterThan(0);
    expect(screen.queryByText(/"squareFeet"/i)).not.toBeInTheDocument();
  });

  it("trains with sample fallback when the table is blank", async () => {
    const user = userEvent.setup();
    render(<AlgorithmWorkspace slug="linear-regression" />);

    await user.click(screen.getByRole("button", { name: /train model/i }));

    await waitFor(() =>
      expect(screen.getByText(/using bundled sample data/i)).toBeInTheDocument(),
    );
    expect(screen.getByText(/5 sample rows/i)).toBeInTheDocument();
  });

  it("moves the active training row into the prediction form after training", async () => {
    const user = userEvent.setup();
    render(<AlgorithmWorkspace slug="k-means" />);

    await user.click(screen.getByRole("button", { name: /fill samples/i }));
    const trainingInputs = screen.getAllByRole("spinbutton");
    await user.clear(trainingInputs[0]);
    await user.type(trainingInputs[0], "66");
    await user.clear(trainingInputs[1]);
    await user.type(trainingInputs[1], "95");
    await user.clear(trainingInputs[2]);
    await user.type(trainingInputs[2], "2");
    await user.click(screen.getByRole("button", { name: /train model/i }));

    await waitFor(() =>
      expect(
        screen.getByRole("heading", { name: /prediction input/i }),
      ).toBeInTheDocument(),
    );

    const predictionInputs = screen.getAllByRole("spinbutton");
    expect(predictionInputs[0]).toHaveValue(66);
    expect(predictionInputs[1]).toHaveValue(95);
    expect(predictionInputs[2]).toHaveValue(2);
  });
});
