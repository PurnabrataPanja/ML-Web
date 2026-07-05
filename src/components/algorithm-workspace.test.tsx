import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { AlgorithmCatalog } from "./algorithm-catalog";
import { AlgorithmWorkspace } from "./algorithm-workspace";

describe("algorithm catalog", () => {
  it("renders all algorithm links", () => {
    render(<AlgorithmCatalog />);

    expect(screen.getByRole("heading", { name: /learn algorithms/i })).toBeInTheDocument();
    expect(screen.getAllByText(/open workspace/i)).toHaveLength(8);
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
});
