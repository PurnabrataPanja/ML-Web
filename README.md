# ML Playground

ML Playground is a free, browser-only machine-learning learning app. Users pick
an algorithm, edit 5, 10, or 20 sample rows, train locally in the browser, run a
prediction, and study beginner explanations plus formula-based Learn More
sections. No login, backend, database, API key, or paid service is required.

## Live Workflow

1. Open the algorithm catalog.
2. Choose one algorithm workspace.
3. Enter rows manually or leave the table blank to use bundled sample data.
4. Click `Train model`.
5. Review the personalized model summary, metrics, and graph/table insight.
6. Run a prediction from the generated input form. After training, the form is
   seeded from the active training rows or the bundled fallback rows.
7. Open `Learn` for beginner theory and the in-depth mathematical model.

## Algorithms And Outputs

| Algorithm | Learning task | Output | Visual insight |
| --- | --- | --- | --- |
| Linear Regression | House price regression | Price in lakh INR | Actual vs fitted prices |
| Logistic Regression | Student pass/fail classification | Class and probability | Per-row positive probability with 50% threshold |
| Decision Tree | Loan approval classification | Tree leaf class | Actual-vs-predicted confusion matrix |
| Support Vector Machine | Spam classification | Margin-side class | Signed margin bars with decision boundary |
| K-Nearest Neighbor | Fruit classification | Neighbor-vote class | KNN vote confusion matrix |
| K-Means Clustering | Customer segmentation | Closest centroid profile and distance | Cluster-colored scatter plot |
| Principal Component Analysis (PCA) | Dimensionality reduction | PC1 and PC2 projection | PCA projection scatter plot |
| Recommendation System | Rating prediction | Predicted rating | Item cosine-similarity matrix |
| Deep Learning | Weather play/no-play classification | Neural-network class and probability | Sigmoid output probability with 50% threshold |

## Mathematical Behavior

- Linear Regression fits a multivariate linear equation and reports RMSE and
  R-squared.
- Logistic Regression uses scaled features, a sigmoid probability, and a 0.50
  classification threshold.
- Decision Tree uses CART-style Gini splitting and exposes prediction quality
  through a confusion matrix.
- SVM trains a linear separating boundary and visualizes each row's signed
  margin.
- KNN stores scaled examples and predicts by nearest-neighbor voting.
- K-Means clusters scaled data, reports inertia, names each segment from its
  learned centroid values, and predicts by nearest centroid distance.
- PCA standardizes numeric columns, builds a covariance matrix, extracts the top
  components, and projects rows into PC space.
- Recommendation uses item-based collaborative filtering with cosine similarity
  and weighted rating prediction.
- Deep Learning trains a small TensorFlow.js neural network with one hidden
  layer and sigmoid output.

## Data And Privacy

- All training and prediction runs happen in the browser.
- Blank training tables intentionally fall back to bundled sample rows.
- Optional draft rows are stored only in `localStorage`.
- No cookies, accounts, uploads, backend API, database, or remote ML service are
  used.

## Local Setup

```bash
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000). If that port is busy,
Next.js may offer another localhost port.

## Quality Checks

```bash
npm run lint
npx tsc --noEmit
npm test
npm run build
npm audit --omit=dev
```

The test suite covers validation, fallback sample selection, training and
prediction adapters, input-sensitive prediction output, math-output invariants,
graph metadata, recommendation similarity bounds, and workspace interactions.

## Browser QA Checklist

Before deployment, verify these flows in the browser:

- Catalog shows all 9 algorithms.
- Each algorithm can train with a blank table and uses sample fallback data.
- Each algorithm can run prediction after training.
- Changing prediction inputs changes the displayed value, probability, distance,
  margin, neighbor evidence, projection, or recommendation evidence.
- Each workspace shows a personalized model summary.
- Each graph or matrix has a specific title and explains real model insight.
- `Learn` contains beginner theory and formula-based Learn More content.
- No raw code, JSON fragments, `undefined`, `NaN`, or `[object Object]` text is
  visible in the UI.

## Vercel Deployment

1. Push the repository to GitHub.
2. Import the repository in Vercel.
3. Keep the framework preset as Next.js.
4. Use the install command:

```bash
npm ci
```

5. Use the build command:

```bash
npm run build
```

No environment variables are required. The checked-in Next config uses
`output: "export"`, so Vercel can deploy the pre-rendered static output. The
app does not use `next/font/google` or other build-time network font fetches,
which keeps the build reliable in Vercel and restricted CI environments.

## Project Structure

- `src/app/`: static App Router pages for the catalog and algorithm workspaces.
- `src/components/`: catalog, workspace, charts, math blocks, and component
  tests.
- `src/lib/algorithms/`: algorithm registry, sample data, validation, engines,
  math explanations, and engine tests.

## Scope

This is an educational playground for tiny datasets of 5, 10, or 20 rows. It is
not intended for production-scale ML training, confidential data processing, or
large model serving.
