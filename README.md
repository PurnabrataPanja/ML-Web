# ML Playground

ML Playground is a free, browser-only learning app for common machine learning
algorithms. Users choose an algorithm, enter 5, 10, or 20 rows, train the model
locally, run predictions, and read beginner plus math-focused explanations.

## Algorithms

- Linear Regression
- Logistic Regression
- Decision Tree
- Support Vector Machine
- K-Nearest Neighbor
- K-Means Clustering
- Principal Component Analysis (PCA)
- Recommendation System
- Deep Learning with TensorFlow.js

## Why It Is Browser-Only

- No login or account system.
- No backend API and no database.
- User-entered training data stays in the browser.
- Optional table drafts are stored only in `localStorage`.
- The app can deploy on Vercel as a static Next.js export.

## Local Setup

```bash
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000).

## Quality Checks

```bash
npm test
npm run lint
npm run build
npm audit --omit=dev
```

The production build writes a static export to `out/`.

## Vercel Deployment

1. Push the repository to GitHub.
2. Import the repository in Vercel.
3. Keep the default framework preset as Next.js.
4. Use the default build command:

```bash
npm run build
```

No environment variables are required.

## Project Structure

- `src/lib/algorithms/`: algorithm definitions, sample data, validation, training engines, and tests.
- `src/components/`: catalog, workspace, charts, math rendering, and component tests.
- `src/app/`: static App Router pages for the catalog and algorithm workspaces.

## Notes

This app is designed for educational datasets of 5, 10, or 20 rows. It is not a
production ML training platform for large datasets.
