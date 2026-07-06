import MultivariateLinearRegression from "ml-regression-multivariate-linear";
import { DecisionTreeClassifier } from "ml-cart";
import { kmeans } from "ml-kmeans";
import KNN from "ml-knn";
import SVM from "ml-svm";
import {
  accuracy,
  euclideanDistance,
  featureFields,
  fitScaler,
  formatIndianCurrencyLakh,
  formatNumber,
  matrixFromRows,
  rSquared,
  rmse,
  round,
  scaleMatrix,
  scalePoint,
  sigmoid,
  targetField,
} from "./helpers";
import type {
  AlgorithmDefinition,
  DataRow,
  PredictionResult,
  TrainResult,
  TrainedModel,
  TrainingField,
} from "./types";

type DefinitionShape = Pick<
  AlgorithmDefinition,
  "slug" | "name" | "fields" | "targetField"
>;

interface KMeansCentroidProfile {
  label: string;
  descriptor: string;
  center: number[];
  size: number;
  summary: string;
}

function requireTarget(definition: DefinitionShape): TrainingField {
  const field = targetField(definition.fields);
  if (!field) {
    throw new Error(`${definition.name} requires a target field.`);
  }
  return field;
}

function classLabels(field: TrainingField): [string, string] {
  const options = field.options ?? ["No", "Yes"];
  return [options[0] ?? "No", options[1] ?? "Yes"];
}

function labelRows(
  rows: DataRow[],
  target: TrainingField,
): { actual: string[]; positive: string; negative: string; numeric: number[] } {
  const [negative, positive] = classLabels(target);
  const actual = rows.map((row) => String(row[target.key]));
  return {
    actual,
    positive,
    negative,
    numeric: actual.map((value) => (value === positive ? 1 : 0)),
  };
}

function formatFieldValue(
  field: TrainingField,
  value: string | number | undefined,
): string {
  if (value === undefined || value === "") {
    return "blank";
  }

  return `${value}${field.unit ? ` ${field.unit}` : ""}`;
}

function formatFeatureInputs(fields: TrainingField[], input: DataRow): string[] {
  return fields.map(
    (field) => `${field.label}: ${formatFieldValue(field, input[field.key])}`,
  );
}

function formatNumericFeatureValues(
  fields: TrainingField[],
  values: number[],
  digits = 1,
): string {
  return fields
    .map((field, index) => {
      const value = values[index] ?? 0;
      return `${field.label} ${formatNumber(value, digits)}${field.unit ? ` ${field.unit}` : ""}`;
    })
    .join(", ");
}

function unscalePoint(
  point: number[],
  scaler: ReturnType<typeof fitScaler>,
): number[] {
  return point.map(
    (value, index) => value * scaler.deviations[index] + scaler.means[index],
  );
}

function findFeatureIndex(
  fields: TrainingField[],
  pattern: RegExp,
  fallback: number,
): number {
  const found = fields.findIndex(
    (field) => pattern.test(field.key) || pattern.test(field.label),
  );
  if (found >= 0) return found;
  return Math.max(0, Math.min(fallback, fields.length - 1));
}

function conciseFeatureName(field: TrainingField): string {
  const label = field.label.toLowerCase();
  if (label.includes("spend")) return "spend";
  if (label.includes("visit")) return "visits";
  if (label.includes("age")) return "age";
  if (label.includes("income")) return "income";
  if (label.includes("rating")) return "rating";
  return label.replace(/^annual\s+|^monthly\s+/, "");
}

function bandFor(value: number, values: number[]): "low" | "medium" | "high" | "similar" {
  const min = Math.min(...values);
  const max = Math.max(...values);
  if (Math.abs(max - min) < 1e-9) return "similar";

  const ratio = (value - min) / (max - min);
  if (ratio < 0.34) return "low";
  if (ratio < 0.67) return "medium";
  return "high";
}

function buildKMeansCentroidProfiles(
  features: TrainingField[],
  scaledCentroids: number[][],
  scaler: ReturnType<typeof fitScaler>,
  clusterSizes: number[],
): KMeansCentroidProfile[] {
  const centers = scaledCentroids.map((centroid) => unscalePoint(centroid, scaler));
  const primaryIndex = findFeatureIndex(
    features,
    /spend|income|amount|price|rating|score|value/i,
    1,
  );
  const secondaryIndex = findFeatureIndex(
    features,
    /visit|frequency|activity|count|order|session/i,
    Math.min(2, features.length - 1),
  );
  const primaryValues = centers.map((center) => center[primaryIndex] ?? 0);
  const secondaryValues = centers.map((center) => center[secondaryIndex] ?? 0);

  return centers.map((center, index) => {
    const primaryBand = bandFor(center[primaryIndex] ?? 0, primaryValues);
    const secondaryBand = bandFor(center[secondaryIndex] ?? 0, secondaryValues);
    const primaryName = conciseFeatureName(features[primaryIndex]);
    const secondaryName = conciseFeatureName(features[secondaryIndex]);
    const descriptor =
      primaryIndex === secondaryIndex
        ? `${primaryBand} ${primaryName} segment`
        : `${primaryBand} ${primaryName}, ${secondaryBand} ${secondaryName} segment`;

    return {
      label: `Cluster ${index + 1}`,
      descriptor,
      center,
      size: clusterSizes[index] ?? 0,
      summary: formatNumericFeatureValues(features, center),
    };
  });
}

export async function trainLinearRegression(
  definition: DefinitionShape,
  rows: DataRow[],
  source: "user" | "sample",
): Promise<TrainResult> {
  const features = featureFields(definition.fields);
  const target = requireTarget(definition);
  const x = matrixFromRows(rows, features);
  const y = rows.map((row) => [Number(row[target.key])]);
  const model = new MultivariateLinearRegression(x, y, { intercept: true });
  const actual = y.map(([value]) => value);
  const predicted = x.map((row) => model.predict(row)[0]);
  const weights = model.weights.map(([value]) => value);
  const rmseValue = rmse(actual, predicted);
  const rSquaredValue = rSquared(actual, predicted);

  return {
    algorithmSlug: definition.slug,
    source,
    rowCount: rows.length,
    model: {
      kind: definition.slug,
      payload: { model, features, target, weights },
      metadata: { features: features.map((field) => field.label) },
    },
    summary: `Fitted a straight-line relationship from ${features.length} input features to ${target.label}.`,
    modelSummary: {
      title: "Price relationship fitted",
      description: `This ${source} dataset produced a straight-line price model using ${features.map((field) => field.label).join(", ")}.`,
      insights: [
        `${formatNumber(rSquaredValue * 100, 1)}% of the training price variation is explained by the fitted line.`,
        `Average row-level error is about ${formatNumber(rmseValue, 2)} lakh INR.`,
        "The chart lets you compare actual prices against the model's fitted price row by row.",
      ],
    },
    metrics: [
      { label: "RMSE", value: formatNumber(rmseValue, 2), tone: "good" },
      { label: "R squared", value: formatNumber(rSquaredValue, 3) },
      { label: "Rows trained", value: String(rows.length) },
    ],
    visual: {
      title: "Actual vs fitted home prices",
      description:
        "Each row shows the known price beside the price predicted by the learned linear equation.",
      type: "regression",
      xKey: "row",
      actualKey: "actual",
      predictedKey: "predicted",
      data: actual.map((value, index) => ({
        row: `Row ${index + 1}`,
        actual: round(value, 2),
        predicted: round(predicted[index], 2),
      })),
    },
  };
}

export async function predictLinearRegression(
  definition: DefinitionShape,
  trainedModel: TrainedModel,
  input: DataRow,
): Promise<PredictionResult> {
  const payload = trainedModel.payload as {
    model: MultivariateLinearRegression;
    features: TrainingField[];
    target: TrainingField;
  };
  const point = matrixFromRows([input], payload.features)[0];
  const prediction = payload.model.predict(point)[0];
  const formattedPrediction =
    payload.target.unit === "lakh INR"
      ? formatIndianCurrencyLakh(prediction)
      : `${formatNumber(prediction, 2)}${payload.target.unit ? ` ${payload.target.unit}` : ""}`;

  return {
    title: `${payload.target.label} prediction`,
    value: formattedPrediction,
    details: formatFeatureInputs(featureFields(definition.fields), input),
  };
}

export async function trainLogisticRegression(
  definition: DefinitionShape,
  rows: DataRow[],
  source: "user" | "sample",
): Promise<TrainResult> {
  const features = featureFields(definition.fields);
  const target = requireTarget(definition);
  const xRaw = matrixFromRows(rows, features);
  const scaler = fitScaler(xRaw);
  const x = scaleMatrix(xRaw, scaler);
  const labels = labelRows(rows, target);

  let bias = 0;
  const weights = Array.from({ length: features.length }, () => 0);
  const learningRate = 0.12;

  for (let epoch = 0; epoch < 1400; epoch += 1) {
    const gradients = Array.from({ length: features.length }, () => 0);
    let biasGradient = 0;

    for (let rowIndex = 0; rowIndex < x.length; rowIndex += 1) {
      const score =
        bias + x[rowIndex].reduce((sum, value, index) => sum + value * weights[index], 0);
      const error = sigmoid(score) - labels.numeric[rowIndex];
      biasGradient += error;
      for (let index = 0; index < weights.length; index += 1) {
        gradients[index] += error * x[rowIndex][index];
      }
    }

    bias -= (learningRate * biasGradient) / x.length;
    for (let index = 0; index < weights.length; index += 1) {
      weights[index] -= (learningRate * gradients[index]) / x.length;
    }
  }

  const probabilities = x.map((row) =>
    sigmoid(bias + row.reduce((sum, value, index) => sum + value * weights[index], 0)),
  );
  const predicted = probabilities.map((probability) =>
    probability >= 0.5 ? labels.positive : labels.negative,
  );
  const accuracyValue = accuracy(labels.actual, predicted);

  return {
    algorithmSlug: definition.slug,
    source,
    rowCount: rows.length,
    model: {
      kind: definition.slug,
      payload: { weights, bias, scaler, features, target, labels },
      metadata: { positiveClass: labels.positive },
    },
    summary: `Learned a probability curve for the ${labels.positive} class using gradient descent.`,
    modelSummary: {
      title: `${labels.positive} probability model`,
      description: `This ${source} student dataset learned how study habits move the probability toward ${labels.positive} or ${labels.negative}.`,
      insights: [
        `${formatNumber(accuracyValue * 100, 1)}% of the training rows are classified correctly at the 0.50 threshold.`,
        `The output is a probability for ${labels.positive}, not just a hard label.`,
        "The graph shows which rows sit close to or far from the decision threshold.",
      ],
    },
    metrics: [
      {
        label: "Training accuracy",
        value: `${formatNumber(accuracyValue * 100, 1)}%`,
        tone: "good",
      },
      { label: "Decision threshold", value: "0.50" },
      { label: "Rows trained", value: String(rows.length) },
    ],
    visual: {
      title: `${labels.positive} probability by row`,
      description:
        "Bars above 50% are classified as the positive class; lower bars remain the negative class.",
      type: "bars",
      xKey: "row",
      yKey: "probability",
      referenceLine: { label: "Decision threshold", value: 50 },
      data: probabilities.map((probability, index) => ({
        row: `Row ${index + 1}`,
        probability: round(probability * 100, 1),
      })),
    },
  };
}

export async function predictLogisticRegression(
  _definition: DefinitionShape,
  trainedModel: TrainedModel,
  input: DataRow,
): Promise<PredictionResult> {
  const payload = trainedModel.payload as {
    weights: number[];
    bias: number;
    scaler: ReturnType<typeof fitScaler>;
    features: TrainingField[];
    labels: { positive: string; negative: string };
  };
  const point = scalePoint(matrixFromRows([input], payload.features)[0], payload.scaler);
  const probability = sigmoid(
    payload.bias + point.reduce((sum, value, index) => sum + value * payload.weights[index], 0),
  );
  const predicted = probability >= 0.5 ? payload.labels.positive : payload.labels.negative;

  return {
    title: "Class prediction",
    value: predicted,
    confidence: `${formatNumber(Math.max(probability, 1 - probability) * 100, 1)}% confidence`,
    details: [
      `Probability of ${payload.labels.positive}: ${formatNumber(probability * 100, 1)}%`,
      ...formatFeatureInputs(payload.features, input),
    ],
  };
}

export async function trainDecisionTree(
  definition: DefinitionShape,
  rows: DataRow[],
  source: "user" | "sample",
): Promise<TrainResult> {
  const features = featureFields(definition.fields);
  const target = requireTarget(definition);
  const x = matrixFromRows(rows, features);
  const labels = rows.map((row) => String(row[target.key]));
  const model = new DecisionTreeClassifier({
    gainFunction: "gini",
    splitFunction: "mean",
    minNumSamples: 1,
    maxDepth: 4,
  });
  const labelValues = [...new Set(labels)];
  const numericLabels = labels.map((label) => labelValues.indexOf(label));
  model.train(x, numericLabels);
  const predicted = model.predict(x).map((index) => labelValues[Number(index)]);
  const accuracyValue = accuracy(labels, predicted);

  return {
    algorithmSlug: definition.slug,
    source,
    rowCount: rows.length,
    model: {
      kind: definition.slug,
      payload: { model, features, target, labelValues },
      metadata: { tree: model.toJSON() },
    },
    summary: "Built a small CART decision tree that asks feature questions until it reaches a class.",
    modelSummary: {
      title: "Loan rules learned",
      description: `This ${source} loan dataset became a compact tree with split questions over ${features.map((field) => field.label).join(", ")}.`,
      insights: [
        `${formatNumber(accuracyValue * 100, 1)}% of training decisions match the learned tree leaves.`,
        `The tree can predict ${labelValues.join(" or ")} outcomes.`,
        "The class chart shows whether the training table is balanced or leaning toward one decision.",
      ],
    },
    metrics: [
      {
        label: "Training accuracy",
        value: `${formatNumber(accuracyValue * 100, 1)}%`,
        tone: "good",
      },
      { label: "Max depth", value: "4" },
      { label: "Rows trained", value: String(rows.length) },
    ],
    visual: confusionMatrixVisual(
      labels,
      predicted,
      "Tree prediction matrix",
      "Rows compare actual approval labels against the tree's predicted leaf labels.",
    ),
  };
}

export async function predictDecisionTree(
  _definition: DefinitionShape,
  trainedModel: TrainedModel,
  input: DataRow,
): Promise<PredictionResult> {
  const payload = trainedModel.payload as {
    model: DecisionTreeClassifier;
    features: TrainingField[];
    labelValues: string[];
  };
  const point = matrixFromRows([input], payload.features)[0];
  const predictedIndex = Number(payload.model.predict([point])[0]);
  const predicted = payload.labelValues[predictedIndex] ?? String(predictedIndex);

  return {
    title: "Tree leaf prediction",
    value: predicted,
    details: [
      `Encoded input path: ${point.map((value) => formatNumber(value, 2)).join(" -> ")}`,
      ...formatFeatureInputs(payload.features, input),
    ],
  };
}

export async function trainSvm(
  definition: DefinitionShape,
  rows: DataRow[],
  source: "user" | "sample",
): Promise<TrainResult> {
  const features = featureFields(definition.fields);
  const target = requireTarget(definition);
  const labelInfo = labelRows(rows, target);
  const xRaw = matrixFromRows(rows, features);
  const scaler = fitScaler(xRaw);
  const x = scaleMatrix(xRaw, scaler);
  const y = labelInfo.actual.map((value) => (value === labelInfo.positive ? 1 : -1));
  const model = new SVM({ kernel: "linear", c: 1, tol: 1e-4, maxPasses: 20 });
  model.train(x, y);
  const predicted = model
    .predict(x)
    .map((value) => (value === 1 ? labelInfo.positive : labelInfo.negative));
  const margins = model.margin(x);
  const accuracyValue = accuracy(labelInfo.actual, predicted);
  const averageMargin =
    margins.reduce((a, b) => a + Math.abs(b), 0) / margins.length;

  return {
    algorithmSlug: definition.slug,
    source,
    rowCount: rows.length,
    model: {
      kind: definition.slug,
      payload: { model, scaler, features, target, labels: labelInfo },
      metadata: { kernel: "linear" },
    },
    summary: "Found a linear boundary that separates the two classes with the widest margin it can.",
    modelSummary: {
      title: "Spam boundary fitted",
      description: `This ${source} message dataset learned a linear margin between ${labelInfo.positive} and ${labelInfo.negative} examples.`,
      insights: [
        `${formatNumber(accuracyValue * 100, 1)}% of training messages land on the expected side of the boundary.`,
        `Average absolute margin is ${formatNumber(averageMargin, 2)} after feature scaling.`,
        "Rows with small bars are closest to the separating boundary and are the most informative.",
      ],
    },
    metrics: [
      {
        label: "Training accuracy",
        value: `${formatNumber(accuracyValue * 100, 1)}%`,
        tone: "good",
      },
      { label: "Kernel", value: "Linear" },
      { label: "Avg margin", value: formatNumber(averageMargin, 2) },
    ],
    visual: {
      title: "Margin strength by message",
      description:
        "Positive and negative bars show which side of the SVM boundary each row sits on.",
      type: "bars",
      xKey: "row",
      yKey: "margin",
      referenceLine: { label: "Decision boundary", value: 0 },
      data: margins.map((margin, index) => ({
        row: `Row ${index + 1}`,
        margin: round(margin, 2),
      })),
    },
  };
}

export async function predictSvm(
  _definition: DefinitionShape,
  trainedModel: TrainedModel,
  input: DataRow,
): Promise<PredictionResult> {
  const payload = trainedModel.payload as {
    model: SVM;
    scaler: ReturnType<typeof fitScaler>;
    features: TrainingField[];
    labels: { positive: string; negative: string };
  };
  const point = scalePoint(matrixFromRows([input], payload.features)[0], payload.scaler);
  const raw = payload.model.predict([point])[0];
  const margin = payload.model.margin([point])[0];
  const predicted = raw === 1 ? payload.labels.positive : payload.labels.negative;

  return {
    title: "Margin-side prediction",
    value: predicted,
    confidence: `Margin ${formatNumber(margin, 2)}`,
    details: [
      `Scaled point: ${point.map((value) => formatNumber(value, 2)).join(", ")}`,
      ...formatFeatureInputs(payload.features, input),
    ],
  };
}

export async function trainKnn(
  definition: DefinitionShape,
  rows: DataRow[],
  source: "user" | "sample",
): Promise<TrainResult> {
  const features = featureFields(definition.fields);
  const target = requireTarget(definition);
  const xRaw = matrixFromRows(rows, features);
  const scaler = fitScaler(xRaw);
  const x = scaleMatrix(xRaw, scaler);
  const labels = rows.map((row) => String(row[target.key]));
  const k = Math.min(3, rows.length);
  const model = new KNN(x, labels, { k });
  const predicted = model.predict(x).map(String);
  const accuracyValue = accuracy(labels, predicted);
  const labelValues = [...new Set(labels)];

  return {
    algorithmSlug: definition.slug,
    source,
    rowCount: rows.length,
    model: {
      kind: definition.slug,
      payload: { model, scaler, features, target, labels, points: x },
      metadata: { k },
    },
    summary: `Stored all rows and will vote from the ${k} nearest neighbors for every prediction.`,
    modelSummary: {
      title: "Neighbor memory ready",
      description: `This ${source} fruit dataset stores scaled examples and uses the ${k} nearest rows for every vote.`,
      insights: [
        `${formatNumber(accuracyValue * 100, 1)}% of training rows are recovered by their neighbors.`,
        `The model currently knows ${labelValues.join(", ")} classes.`,
        "The chart shows whether any fruit class has too few examples for reliable voting.",
      ],
    },
    metrics: [
      {
        label: "Training accuracy",
        value: `${formatNumber(accuracyValue * 100, 1)}%`,
        tone: "good",
      },
      { label: "Neighbors", value: String(k) },
      { label: "Rows stored", value: String(rows.length) },
    ],
    visual: confusionMatrixVisual(
      labels,
      predicted,
      "KNN vote matrix",
      "Rows compare the stored fruit labels against KNN's nearest-neighbor vote on the same training points.",
    ),
  };
}

export async function predictKnn(
  _definition: DefinitionShape,
  trainedModel: TrainedModel,
  input: DataRow,
): Promise<PredictionResult> {
  const payload = trainedModel.payload as {
    model: KNN;
    scaler: ReturnType<typeof fitScaler>;
    features: TrainingField[];
    labels: string[];
    points: number[][];
  };
  const point = scalePoint(matrixFromRows([input], payload.features)[0], payload.scaler);
  const predicted = String(payload.model.predict([point])[0]);
  const neighbors = payload.points
    .map((row, index) => ({
      label: payload.labels[index],
      distance: euclideanDistance(row, point),
    }))
    .sort((a, b) => a.distance - b.distance)
    .slice(0, 3);

  return {
    title: "Nearest-neighbor vote",
    value: predicted,
    confidence: `${neighbors.filter((neighbor) => neighbor.label === predicted).length}/3 nearest rows agree`,
    details: [
      `Your input: ${formatNumericFeatureValues(payload.features, matrixFromRows([input], payload.features)[0])}`,
      ...neighbors.map(
        (neighbor, index) =>
          `Neighbor ${index + 1}: ${neighbor.label}, distance ${formatNumber(neighbor.distance, 2)}`,
      ),
    ],
  };
}

export async function trainKMeans(
  definition: DefinitionShape,
  rows: DataRow[],
  source: "user" | "sample",
): Promise<TrainResult> {
  const features = featureFields(definition.fields);
  const xRaw = matrixFromRows(rows, features);
  const scaler = fitScaler(xRaw);
  const x = scaleMatrix(xRaw, scaler);
  const clusterCount = Math.min(3, rows.length);
  const result = kmeans(x, clusterCount, { seed: 11, maxIterations: 100 });
  const inertia = x.reduce((sum, row, index) => {
    const centroid = result.centroids[result.clusters[index]];
    return sum + euclideanDistance(row, centroid) ** 2;
  }, 0);
  const clusterSizes = result.centroids.map(
    (_, clusterIndex) =>
      result.clusters.filter((cluster) => cluster === clusterIndex).length,
  );
  const centroidProfiles = buildKMeansCentroidProfiles(
    features,
    result.centroids,
    scaler,
    clusterSizes,
  );

  return {
    algorithmSlug: definition.slug,
    source,
    rowCount: rows.length,
    model: {
      kind: definition.slug,
      payload: { result, scaler, features, centroidProfiles },
      metadata: { clusterCount },
    },
    summary: `Grouped the rows into ${clusterCount} clusters by repeatedly moving centroids.`,
    modelSummary: {
      title: "Customer segments formed",
      description: `This ${source} customer dataset was organized into ${clusterCount} behavior groups using scaled ${features.map((field) => field.label).join(", ")} values.`,
      insights: [
        `Cluster profiles are ${centroidProfiles.map((profile) => `${profile.label}: ${profile.descriptor} (${profile.size} rows)`).join("; ")}.`,
        `Inertia is ${formatNumber(inertia, 2)}; lower values mean tighter groups for this dataset.`,
        "The scatter plot uses the first two features so you can see how rows separate visually.",
      ],
    },
    metrics: [
      { label: "Clusters", value: String(clusterCount), tone: "good" },
      { label: "Iterations", value: String(result.iterations) },
      { label: "Inertia", value: formatNumber(inertia, 2) },
    ],
    visual: {
      title: "Customer clusters on spending behavior",
      description:
        "Each point is a training row colored by its nearest centroid assignment.",
      type: "scatter",
      xKey: features[0].label,
      yKey: features[1].label,
      groupKey: "cluster",
      data: rows.map((row, index) => ({
        [features[0].label]: Number(row[features[0].key]),
        [features[1].label]: Number(row[features[1].key]),
        cluster: `${centroidProfiles[result.clusters[index]].label}: ${centroidProfiles[result.clusters[index]].descriptor}`,
      })),
    },
  };
}

export async function predictKMeans(
  _definition: DefinitionShape,
  trainedModel: TrainedModel,
  input: DataRow,
): Promise<PredictionResult> {
  const payload = trainedModel.payload as {
    result: { centroids: number[][] };
    scaler: ReturnType<typeof fitScaler>;
    features: TrainingField[];
    centroidProfiles?: KMeansCentroidProfile[];
  };
  const rawPoint = matrixFromRows([input], payload.features)[0];
  const point = scalePoint(rawPoint, payload.scaler);
  const distances = payload.result.centroids.map((centroid) =>
    euclideanDistance(point, centroid),
  );
  const bestIndex = distances.indexOf(Math.min(...distances));
  const profiles =
    payload.centroidProfiles ??
    buildKMeansCentroidProfiles(
      payload.features,
      payload.result.centroids,
      payload.scaler,
      payload.result.centroids.map(() => 0),
    );
  const bestProfile = profiles[bestIndex];

  return {
    title: "Closest centroid",
    value: `${bestProfile.label}: ${bestProfile.descriptor}`,
    confidence: `Nearest scaled distance ${formatNumber(distances[bestIndex], 2)}`,
    details: [
      `Your input: ${formatNumericFeatureValues(payload.features, rawPoint)}`,
      `Nearest center: ${bestProfile.summary}`,
      ...distances.map(
        (distance, index) =>
          `${profiles[index].label} (${profiles[index].descriptor}): distance ${formatNumber(distance, 2)}`,
      ),
    ],
  };
}

export async function trainPca(
  definition: DefinitionShape,
  rows: DataRow[],
  source: "user" | "sample",
): Promise<TrainResult> {
  const features = featureFields(definition.fields);
  const raw = matrixFromRows(rows, features);
  const scaler = fitScaler(raw);
  const scaled = scaleMatrix(raw, scaler);
  const covariance = covarianceMatrix(scaled);
  const first = principalComponent(covariance, 0);
  const deflated = deflateMatrix(covariance, first.value, first.vector);
  let second = principalComponent(deflated, 1);
  if (Math.abs(second.value) < 1e-8) {
    second = { value: 0, vector: orthogonalVector(first.vector) };
  }
  const components = [first.vector, second.vector];
  const eigenvalues = [Math.max(first.value, 0), Math.max(second.value, 0)];
  const totalVariance = Math.max(
    covariance.reduce((sum, row, index) => sum + Math.max(row[index], 0), 0),
    eigenvalues.reduce((sum, value) => sum + value, 0),
    1,
  );
  const explainedVariance = eigenvalues.map((value) => value / totalVariance);
  const projected = scaled.map((row) => projectOntoComponents(row, components));

  return {
    algorithmSlug: definition.slug,
    source,
    rowCount: rows.length,
    model: {
      kind: definition.slug,
      payload: { features, scaler, components, eigenvalues, explainedVariance, projected },
      metadata: { components: 2 },
    },
    summary:
      "Centered and scaled the rows, then found the two strongest directions of variation.",
    modelSummary: {
      title: "Principal directions found",
      description: `This ${source} wellness dataset was compressed from ${features.length} numeric columns into PC1 and PC2.`,
      insights: [
        `PC1 captures ${formatNumber(explainedVariance[0] * 100, 1)}% of the scaled variation.`,
        `Together PC1 and PC2 capture ${formatNumber((explainedVariance[0] + explainedVariance[1]) * 100, 1)}%.`,
        "The scatter plot shows the transformed rows after PCA rotates the feature space.",
      ],
    },
    metrics: [
      {
        label: "PC1 variance",
        value: `${formatNumber(explainedVariance[0] * 100, 1)}%`,
        tone: "good",
      },
      {
        label: "PC2 variance",
        value: `${formatNumber(explainedVariance[1] * 100, 1)}%`,
      },
      { label: "Rows projected", value: String(rows.length) },
    ],
    visual: {
      title: "Rows projected into PCA space",
      description:
        "The scatter plot shows each training row after projection onto the first two principal components.",
      type: "scatter",
      xKey: "PC 1",
      yKey: "PC 2",
      groupKey: "projection",
      data: projected.map(([pc1, pc2], index) => ({
        "PC 1": round(pc1, 2),
        "PC 2": round(pc2, 2),
        projection: "Projected rows",
        row: `Row ${index + 1}`,
      })),
    },
  };
}

export async function predictPca(
  _definition: DefinitionShape,
  trainedModel: TrainedModel,
  input: DataRow,
): Promise<PredictionResult> {
  const payload = trainedModel.payload as {
    features: TrainingField[];
    scaler: ReturnType<typeof fitScaler>;
    components: number[][];
    explainedVariance: number[];
  };
  const point = scalePoint(matrixFromRows([input], payload.features)[0], payload.scaler);
  const [pc1, pc2] = projectOntoComponents(point, payload.components);
  const explained = payload.explainedVariance
    .slice(0, 2)
    .reduce((sum, value) => sum + value, 0);

  return {
    title: "PCA projection",
    value: `PC1 ${formatNumber(pc1, 2)}, PC2 ${formatNumber(pc2, 2)}`,
    confidence: `${formatNumber(explained * 100, 1)}% variance in first two PCs`,
    details: payload.features.map(
      (field) => `${field.label}: ${input[field.key]}${field.unit ? ` ${field.unit}` : ""}`,
    ),
  };
}

export async function trainRecommendation(
  definition: DefinitionShape,
  rows: DataRow[],
  source: "user" | "sample",
): Promise<TrainResult> {
  const userField = definition.fields.find((field) => field.role === "user");
  const itemField = definition.fields.find((field) => field.role === "item");
  const ratingField = definition.fields.find((field) => field.role === "rating");
  if (!userField || !itemField || !ratingField) {
    throw new Error("Recommendation data needs user, item, and rating fields.");
  }

  const users = [...new Set(rows.map((row) => String(row[userField.key])))];
  const items = [...new Set(rows.map((row) => String(row[itemField.key])))];
  const ratings = new Map<string, number>();
  for (const row of rows) {
    ratings.set(
      `${row[userField.key]}::${row[itemField.key]}`,
      Number(row[ratingField.key]),
    );
  }

  const itemVectors = new Map<string, number[]>();
  for (const item of items) {
    itemVectors.set(
      item,
      users.map((user) => ratings.get(`${user}::${item}`) ?? 0),
    );
  }

  const similarityRows = items.slice(0, 6).map((item) => {
    const row: Record<string, number | string> = { item };
    for (const otherItem of items.slice(0, 4)) {
      row[otherItem] = round(cosine(itemVectors.get(item) ?? [], itemVectors.get(otherItem) ?? []), 2);
    }
    return row;
  });
  const strongestPair = strongestItemSimilarity(items, itemVectors);

  return {
    algorithmSlug: definition.slug,
    source,
    rowCount: rows.length,
    model: {
      kind: definition.slug,
      payload: { rows, users, items, ratings, itemVectors, userField, itemField, ratingField },
      metadata: { users: users.length, items: items.length },
    },
    summary: "Built an item-similarity recommender from user rating patterns.",
    modelSummary: {
      title: "Item similarity map built",
      description: `This ${source} ratings table connected ${users.length} users and ${items.length} items through cosine similarity.`,
      insights: [
        `${rows.length} ratings are available for weighted recommendation scores.`,
        strongestPair
          ? `${strongestPair.a} and ${strongestPair.b} are the closest item pair in this tiny dataset.`
          : "More overlapping ratings will make item similarity more informative.",
        "The matrix shows which items have similar rating patterns across users.",
      ],
    },
    metrics: [
      { label: "Users", value: String(users.length), tone: "good" },
      { label: "Items", value: String(items.length) },
      { label: "Ratings", value: String(rows.length) },
    ],
    visual: {
      title: "Item similarity matrix",
      description:
        "Cells closer to 1 mean two items are rated similarly by the same users.",
      type: "matrix",
      columns: ["item", ...items.slice(0, 4)],
      rows: similarityRows,
    },
  };
}

export async function predictRecommendation(
  _definition: DefinitionShape,
  trainedModel: TrainedModel,
  input: DataRow,
): Promise<PredictionResult> {
  const payload = trainedModel.payload as {
    rows: DataRow[];
    users: string[];
    items: string[];
    ratings: Map<string, number>;
    itemVectors: Map<string, number[]>;
    userField: TrainingField;
    itemField: TrainingField;
    ratingField: TrainingField;
  };
  const user = String(input[payload.userField.key]);
  const item = String(input[payload.itemField.key]);
  const targetVector = payload.itemVectors.get(item);
  if (!targetVector) {
    return {
      title: "Recommendation score",
      value: "No item match",
      details: ["The requested item is not in the trained rating table."],
    };
  }

  let weightedSum = 0;
  let similarityTotal = 0;
  const details: string[] = [];

  for (const otherItem of payload.items) {
    if (otherItem === item) continue;
    const rating = payload.ratings.get(`${user}::${otherItem}`);
    if (!rating) continue;
    const similarity = cosine(targetVector, payload.itemVectors.get(otherItem) ?? []);
    weightedSum += similarity * rating;
    similarityTotal += Math.abs(similarity);
    details.push(
      `${otherItem}: rating ${rating}, similarity ${formatNumber(similarity, 2)}`,
    );
  }

  const itemAverage = averageRating(payload.rows, payload.itemField.key, payload.ratingField.key, item);
  const globalAverage =
    payload.rows.reduce((sum, row) => sum + Number(row[payload.ratingField.key]), 0) /
    payload.rows.length;
  const score =
    similarityTotal > 0
      ? weightedSum / similarityTotal
      : Number.isFinite(itemAverage)
        ? itemAverage
        : globalAverage;

  return {
    title: "Predicted rating",
    value: `${formatNumber(Math.min(5, Math.max(1, score)), 2)} / 5`,
    confidence: similarityTotal > 0 ? "Similarity weighted" : "Average fallback",
    details: [
      `Requested user: ${user}`,
      `Requested item: ${item}`,
      ...(details.length
        ? details
        : ["No overlapping user ratings, so the item/global average was used."]),
    ],
  };
}

export async function trainDeepLearning(
  definition: DefinitionShape,
  rows: DataRow[],
  source: "user" | "sample",
): Promise<TrainResult> {
  const tf = await import("@tensorflow/tfjs");
  const features = featureFields(definition.fields);
  const target = requireTarget(definition);
  const labelInfo = labelRows(rows, target);
  const xRaw = matrixFromRows(rows, features);
  const scaler = fitScaler(xRaw);
  const x = scaleMatrix(xRaw, scaler);
  const y = labelInfo.numeric.map((value) => [value]);

  const model = tf.sequential();
  model.add(tf.layers.dense({ units: 6, activation: "relu", inputShape: [features.length] }));
  model.add(tf.layers.dense({ units: 1, activation: "sigmoid" }));
  model.compile({
    optimizer: tf.train.adam(0.05),
    loss: "binaryCrossentropy",
    metrics: ["accuracy"],
  });

  const xTensor = tf.tensor2d(x);
  const yTensor = tf.tensor2d(y);
  await model.fit(xTensor, yTensor, {
    epochs: 120,
    batchSize: Math.min(8, rows.length),
    shuffle: true,
    verbose: 0,
  });
  const predictionTensor = model.predict(xTensor) as import("@tensorflow/tfjs").Tensor;
  const probabilities = Array.from(await predictionTensor.data());
  xTensor.dispose();
  yTensor.dispose();
  predictionTensor.dispose();
  const predicted = probabilities.map((probability) =>
    probability >= 0.5 ? labelInfo.positive : labelInfo.negative,
  );
  const accuracyValue = accuracy(labelInfo.actual, predicted);

  return {
    algorithmSlug: definition.slug,
    source,
    rowCount: rows.length,
    model: {
      kind: definition.slug,
      payload: { model, scaler, features, target, labels: labelInfo },
      metadata: { layers: 2 },
    },
    summary: "Trained a tiny neural network with one hidden layer using TensorFlow.js.",
    modelSummary: {
      title: "Neural network trained",
      description: `This ${source} weather dataset trained a two-layer TensorFlow.js classifier for ${labelInfo.positive} vs ${labelInfo.negative}.`,
      insights: [
        `${formatNumber(accuracyValue * 100, 1)}% of training rows match the network's output threshold.`,
        "The hidden layer has 6 units, so it can combine weather features non-linearly.",
        "The graph shows the output probability from the final sigmoid neuron for every row.",
      ],
    },
    metrics: [
      {
        label: "Training accuracy",
        value: `${formatNumber(accuracyValue * 100, 1)}%`,
        tone: "good",
      },
      { label: "Hidden units", value: "6" },
      { label: "Epochs", value: "120" },
    ],
    visual: {
      title: `${labelInfo.positive} probability from the neural net`,
      description:
        "Each bar is the final sigmoid output after the hidden layer transforms the input features.",
      type: "bars",
      xKey: "row",
      yKey: "probability",
      referenceLine: { label: "Decision threshold", value: 50 },
      data: probabilities.map((probability, index) => ({
        row: `Row ${index + 1}`,
        probability: round(probability * 100, 1),
      })),
    },
  };
}

export async function predictDeepLearning(
  _definition: DefinitionShape,
  trainedModel: TrainedModel,
  input: DataRow,
): Promise<PredictionResult> {
  const tf = await import("@tensorflow/tfjs");
  const payload = trainedModel.payload as {
    model: import("@tensorflow/tfjs").LayersModel;
    scaler: ReturnType<typeof fitScaler>;
    features: TrainingField[];
    labels: { positive: string; negative: string };
  };
  const point = scalePoint(matrixFromRows([input], payload.features)[0], payload.scaler);
  const tensor = tf.tensor2d([point]);
  const predictionTensor = payload.model.predict(tensor) as import("@tensorflow/tfjs").Tensor;
  const probability = (await predictionTensor.data())[0];
  tensor.dispose();
  predictionTensor.dispose();
  const predicted = probability >= 0.5 ? payload.labels.positive : payload.labels.negative;

  return {
    title: "Neural-network prediction",
    value: predicted,
    confidence: `${formatNumber(Math.max(probability, 1 - probability) * 100, 1)}% confidence`,
    details: [
      `Output neuron probability: ${formatNumber(probability * 100, 1)}%`,
      ...formatFeatureInputs(payload.features, input),
    ],
  };
}

function confusionMatrixVisual(
  actual: string[],
  predicted: string[],
  title: string,
  description: string,
) {
  const labels = [...new Set([...actual, ...predicted])];
  const rows = labels.map((actualLabel) => {
    const row: Record<string, number | string> = { actual: actualLabel };
    for (const predictedLabel of labels) {
      row[predictedLabel] = actual.filter(
        (label, index) =>
          label === actualLabel && predicted[index] === predictedLabel,
      ).length;
    }
    return row;
  });

  if (labels.length === 0) {
    rows.push({ actual: "No labels" });
  }

  return {
    title,
    description,
    type: "matrix" as const,
    columns: ["actual", ...labels],
    rows,
  };
}

function cosine(a: number[], b: number[]): number {
  const dot = a.reduce((sum, value, index) => sum + value * b[index], 0);
  const aMagnitude = Math.sqrt(a.reduce((sum, value) => sum + value ** 2, 0));
  const bMagnitude = Math.sqrt(b.reduce((sum, value) => sum + value ** 2, 0));
  if (aMagnitude === 0 || bMagnitude === 0) return 0;
  return dot / (aMagnitude * bMagnitude);
}

function strongestItemSimilarity(
  items: string[],
  itemVectors: Map<string, number[]>,
): { a: string; b: string; similarity: number } | undefined {
  let strongest:
    | { a: string; b: string; similarity: number }
    | undefined;

  for (let index = 0; index < items.length; index += 1) {
    for (let otherIndex = index + 1; otherIndex < items.length; otherIndex += 1) {
      const a = items[index];
      const b = items[otherIndex];
      const similarity = cosine(
        itemVectors.get(a) ?? [],
        itemVectors.get(b) ?? [],
      );
      if (!strongest || similarity > strongest.similarity) {
        strongest = { a, b, similarity };
      }
    }
  }

  return strongest;
}

function averageRating(
  rows: DataRow[],
  itemKey: string,
  ratingKey: string,
  item: string,
): number {
  const ratings = rows
    .filter((row) => String(row[itemKey]) === item)
    .map((row) => Number(row[ratingKey]));
  return ratings.reduce((sum, rating) => sum + rating, 0) / ratings.length;
}

function covarianceMatrix(matrix: number[][]): number[][] {
  const columns = matrix[0]?.length ?? 0;
  const denominator = Math.max(matrix.length - 1, 1);

  return Array.from({ length: columns }, (_, rowIndex) =>
    Array.from({ length: columns }, (_, columnIndex) => {
      const total = matrix.reduce(
        (sum, row) => sum + row[rowIndex] * row[columnIndex],
        0,
      );
      return total / denominator;
    }),
  );
}

function principalComponent(
  matrix: number[][],
  seedOffset: number,
): { value: number; vector: number[] } {
  let vector = normalizeVector(
    matrix.map((_, index) => (index === seedOffset % matrix.length ? 1 : 0.25)),
  );

  for (let iteration = 0; iteration < 80; iteration += 1) {
    const next = multiplyMatrixVector(matrix, vector);
    if (vectorMagnitude(next) < 1e-10) {
      break;
    }
    vector = normalizeVector(next);
  }

  const value = dotProduct(vector, multiplyMatrixVector(matrix, vector));
  return { value, vector };
}

function deflateMatrix(
  matrix: number[][],
  eigenvalue: number,
  vector: number[],
): number[][] {
  return matrix.map((row, rowIndex) =>
    row.map(
      (value, columnIndex) =>
        value - eigenvalue * vector[rowIndex] * vector[columnIndex],
    ),
  );
}

function orthogonalVector(vector: number[]): number[] {
  if (vector.length < 2) {
    return [1];
  }

  const candidate = [-vector[1], vector[0], ...vector.slice(2).map(() => 0)];
  return normalizeVector(candidate);
}

function projectOntoComponents(
  row: number[],
  components: number[][],
): [number, number] {
  return [
    dotProduct(row, components[0] ?? []),
    dotProduct(row, components[1] ?? []),
  ];
}

function multiplyMatrixVector(matrix: number[][], vector: number[]): number[] {
  return matrix.map((row) => dotProduct(row, vector));
}

function dotProduct(a: number[], b: number[]): number {
  return a.reduce((sum, value, index) => sum + value * (b[index] ?? 0), 0);
}

function normalizeVector(vector: number[]): number[] {
  const magnitude = vectorMagnitude(vector);
  if (magnitude === 0) {
    return vector.map((_, index) => (index === 0 ? 1 : 0));
  }
  return vector.map((value) => value / magnitude);
}

function vectorMagnitude(vector: number[]): number {
  return Math.sqrt(vector.reduce((sum, value) => sum + value ** 2, 0));
}
