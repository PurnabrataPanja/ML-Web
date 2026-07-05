declare module "ml-regression-multivariate-linear" {
  export default class MultivariateLinearRegression {
    weights: number[][];
    constructor(x: number[][], y: number[][], options?: { intercept?: boolean });
    predict(input: number[]): number[];
    toJSON(): Record<string, unknown>;
  }
}

declare module "ml-cart" {
  export class DecisionTreeClassifier {
    constructor(options?: {
      gainFunction?: "gini";
      splitFunction?: "mean";
      minNumSamples?: number;
      maxDepth?: number;
    });
    train(features: number[][], labels: Array<string | number>): void;
    predict(features: number[][]): Array<string | number>;
    toJSON(): Record<string, unknown>;
  }
}

declare module "ml-knn" {
  export default class KNN {
    constructor(
      dataset: number[][],
      labels: Array<string | number>,
      options?: { k?: number },
    );
    predict(features: number[][]): Array<string | number>;
    toJSON(): Record<string, unknown>;
  }
}

declare module "ml-kmeans" {
  export interface KMeansResult {
    clusters: number[];
    centroids: number[][];
    converged: boolean;
    iterations: number;
  }

  export function kmeans(
    data: number[][],
    clusters: number,
    options?: { seed?: number; maxIterations?: number },
  ): KMeansResult;
}

declare module "ml-svm" {
  export default class SVM {
    constructor(options?: {
      kernel?: "linear" | "rbf" | "polynomial" | "sigmoid";
      c?: number;
      tol?: number;
      maxPasses?: number;
    });
    train(features: number[][], labels: number[]): void;
    predict(features: number[][]): number[];
    margin(features: number[][]): number[];
    toJSON(): Record<string, unknown>;
  }
}
