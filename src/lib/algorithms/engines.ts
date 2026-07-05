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
    metrics: [
      { label: "RMSE", value: formatNumber(rmse(actual, predicted), 2), tone: "good" },
      { label: "R squared", value: formatNumber(rSquared(actual, predicted), 3) },
      { label: "Rows trained", value: String(rows.length) },
    ],
    visual: {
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
    details: featureFields(definition.fields).map(
      (field) => `${field.label}: ${input[field.key]}${field.unit ? ` ${field.unit}` : ""}`,
    ),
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
    metrics: [
      {
        label: "Training accuracy",
        value: `${formatNumber(accuracy(labels.actual, predicted) * 100, 1)}%`,
        tone: "good",
      },
      { label: "Decision threshold", value: "0.50" },
      { label: "Rows trained", value: String(rows.length) },
    ],
    visual: {
      type: "bars",
      xKey: "row",
      yKey: "probability",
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
    details: [`Probability of ${payload.labels.positive}: ${formatNumber(probability * 100, 1)}%`],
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
    metrics: [
      {
        label: "Training accuracy",
        value: `${formatNumber(accuracy(labels, predicted) * 100, 1)}%`,
        tone: "good",
      },
      { label: "Max depth", value: "4" },
      { label: "Rows trained", value: String(rows.length) },
    ],
    visual: classCountVisual(labels),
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
    details: ["The tree follows split questions from root to leaf using your feature values."],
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
    metrics: [
      {
        label: "Training accuracy",
        value: `${formatNumber(accuracy(labelInfo.actual, predicted) * 100, 1)}%`,
        tone: "good",
      },
      { label: "Kernel", value: "Linear" },
      { label: "Avg margin", value: formatNumber(margins.reduce((a, b) => a + Math.abs(b), 0) / margins.length, 2) },
    ],
    visual: {
      type: "bars",
      xKey: "row",
      yKey: "margin",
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
    details: ["Positive margin means one side of the boundary; negative margin means the other."],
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
    metrics: [
      {
        label: "Training accuracy",
        value: `${formatNumber(accuracy(labels, predicted) * 100, 1)}%`,
        tone: "good",
      },
      { label: "Neighbors", value: String(k) },
      { label: "Rows stored", value: String(rows.length) },
    ],
    visual: classCountVisual(labels),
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
    details: neighbors.map(
      (neighbor, index) =>
        `Neighbor ${index + 1}: ${neighbor.label}, distance ${formatNumber(neighbor.distance, 2)}`,
    ),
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

  return {
    algorithmSlug: definition.slug,
    source,
    rowCount: rows.length,
    model: {
      kind: definition.slug,
      payload: { result, scaler, features },
      metadata: { clusterCount },
    },
    summary: `Grouped the rows into ${clusterCount} clusters by repeatedly moving centroids.`,
    metrics: [
      { label: "Clusters", value: String(clusterCount), tone: "good" },
      { label: "Iterations", value: String(result.iterations) },
      { label: "Inertia", value: formatNumber(inertia, 2) },
    ],
    visual: {
      type: "scatter",
      xKey: features[0].label,
      yKey: features[1].label,
      groupKey: "cluster",
      data: rows.map((row, index) => ({
        [features[0].label]: Number(row[features[0].key]),
        [features[1].label]: Number(row[features[1].key]),
        cluster: `Cluster ${result.clusters[index] + 1}`,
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
  };
  const point = scalePoint(matrixFromRows([input], payload.features)[0], payload.scaler);
  const distances = payload.result.centroids.map((centroid) =>
    euclideanDistance(point, centroid),
  );
  const bestIndex = distances.indexOf(Math.min(...distances));

  return {
    title: "Closest centroid",
    value: `Cluster ${bestIndex + 1}`,
    confidence: `Distance ${formatNumber(distances[bestIndex], 2)}`,
    details: distances.map(
      (distance, index) => `Cluster ${index + 1}: distance ${formatNumber(distance, 2)}`,
    ),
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
      type: "scatter",
      xKey: "PC 1",
      yKey: "PC 2",
      groupKey: "row",
      data: projected.map(([pc1, pc2], index) => ({
        "PC 1": round(pc1, 2),
        "PC 2": round(pc2, 2),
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
    metrics: [
      { label: "Users", value: String(users.length), tone: "good" },
      { label: "Items", value: String(items.length) },
      { label: "Ratings", value: String(rows.length) },
    ],
    visual: {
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
    details: details.length ? details : ["No overlapping user ratings, so the item/global average was used."],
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
    metrics: [
      {
        label: "Training accuracy",
        value: `${formatNumber(accuracy(labelInfo.actual, predicted) * 100, 1)}%`,
        tone: "good",
      },
      { label: "Hidden units", value: "6" },
      { label: "Epochs", value: "120" },
    ],
    visual: {
      type: "bars",
      xKey: "row",
      yKey: "probability",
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
    details: [`Output neuron probability: ${formatNumber(probability * 100, 1)}%`],
  };
}

function classCountVisual(labels: string[]) {
  const counts = new Map<string, number>();
  for (const label of labels) {
    counts.set(label, (counts.get(label) ?? 0) + 1);
  }

  return {
    type: "bars" as const,
    xKey: "label",
    yKey: "count",
    data: [...counts.entries()].map(([label, count]) => ({ label, count })),
  };
}

function cosine(a: number[], b: number[]): number {
  const dot = a.reduce((sum, value, index) => sum + value * b[index], 0);
  const aMagnitude = Math.sqrt(a.reduce((sum, value) => sum + value ** 2, 0));
  const bMagnitude = Math.sqrt(b.reduce((sum, value) => sum + value ** 2, 0));
  if (aMagnitude === 0 || bMagnitude === 0) return 0;
  return dot / (aMagnitude * bMagnitude);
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
