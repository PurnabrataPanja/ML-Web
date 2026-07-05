import {
  predictDecisionTree,
  predictDeepLearning,
  predictKMeans,
  predictKnn,
  predictLinearRegression,
  predictLogisticRegression,
  predictPca,
  predictRecommendation,
  predictSvm,
  trainDecisionTree,
  trainDeepLearning,
  trainKMeans,
  trainKnn,
  trainLinearRegression,
  trainLogisticRegression,
  trainPca,
  trainRecommendation,
  trainSvm,
} from "./engines";
import type {
  AlgorithmDefinition,
  AlgorithmSlug,
  DataRow,
  ExplanationContext,
  FormulaLine,
  LearningSection,
  MathLearningSection,
  PredictionResult,
  TrainResult,
  TrainedModel,
  TrainingField,
} from "./types";
import { formatNumber } from "./helpers";

type AlgorithmCore = Omit<
  AlgorithmDefinition,
  "train" | "predict" | "explain" | "explainMath"
>;

type Trainer = (
  definition: AlgorithmCore,
  rows: DataRow[],
  source: "user" | "sample",
) => Promise<TrainResult>;

type Predictor = (
  definition: AlgorithmCore,
  model: TrainedModel,
  input: DataRow,
) => Promise<PredictionResult>;

function defineAlgorithm(
  core: AlgorithmCore,
  train: Trainer,
  predict: Predictor,
): AlgorithmDefinition {
  return {
    ...core,
    train: (rows, source) => train(core, rows, source),
    predict: (model, input) => predict(core, model, input),
    explain: (context) => beginnerSections(core, context),
    explainMath: (context) => mathSections(core, context),
  };
}

const yesNo = ["No", "Yes"];

const linearFields: TrainingField[] = [
  {
    key: "squareFeet",
    label: "Square feet",
    type: "number",
    role: "feature",
    description: "Home size.",
    min: 250,
    max: 6000,
  },
  {
    key: "bedrooms",
    label: "Bedrooms",
    type: "number",
    role: "feature",
    description: "Number of bedrooms.",
    min: 1,
    max: 10,
  },
  {
    key: "ageYears",
    label: "Age",
    type: "number",
    role: "feature",
    description: "Home age in years.",
    min: 0,
    max: 120,
    unit: "years",
  },
  {
    key: "priceK",
    label: "Price",
    type: "number",
    role: "target",
    description: "Sale price in lakh rupees.",
    unit: "lakh INR",
    min: 20,
    max: 2000,
  },
];

const logisticFields: TrainingField[] = [
  {
    key: "studyHours",
    label: "Study hours",
    type: "number",
    role: "feature",
    description: "Weekly study hours.",
    min: 0,
    max: 80,
  },
  {
    key: "attendance",
    label: "Attendance",
    type: "number",
    role: "feature",
    description: "Class attendance percentage.",
    min: 0,
    max: 100,
    unit: "%",
  },
  {
    key: "assignmentScore",
    label: "Assignment score",
    type: "number",
    role: "feature",
    description: "Average assignment score.",
    min: 0,
    max: 100,
    unit: "%",
  },
  {
    key: "passed",
    label: "Passed",
    type: "category",
    role: "target",
    description: "Whether the student passed.",
    options: yesNo,
  },
];

const treeFields: TrainingField[] = [
  {
    key: "creditScore",
    label: "Credit score",
    type: "number",
    role: "feature",
    description: "Credit score from 300 to 850.",
    min: 300,
    max: 850,
  },
  {
    key: "incomeK",
    label: "Income",
    type: "number",
    role: "feature",
    description: "Annual income in lakh rupees.",
    min: 5,
    max: 500,
    unit: "lakh INR",
  },
  {
    key: "debtRatio",
    label: "Debt ratio",
    type: "number",
    role: "feature",
    description: "Debt to income ratio.",
    min: 0,
    max: 1,
    step: 0.01,
  },
  {
    key: "approved",
    label: "Approved",
    type: "category",
    role: "target",
    description: "Loan approval decision.",
    options: yesNo,
  },
];

const svmFields: TrainingField[] = [
  {
    key: "wordCount",
    label: "Word count",
    type: "number",
    role: "feature",
    description: "Total words in the message.",
    min: 1,
    max: 1000,
  },
  {
    key: "linkCount",
    label: "Links",
    type: "number",
    role: "feature",
    description: "Number of links in the message.",
    min: 0,
    max: 25,
  },
  {
    key: "urgentWords",
    label: "Urgent words",
    type: "number",
    role: "feature",
    description: "Words such as urgent, win, limited, or free.",
    min: 0,
    max: 80,
  },
  {
    key: "spam",
    label: "Spam",
    type: "category",
    role: "target",
    description: "Whether the message is spam.",
    options: yesNo,
  },
];

const knnFields: TrainingField[] = [
  {
    key: "weightG",
    label: "Weight",
    type: "number",
    role: "feature",
    description: "Fruit weight.",
    min: 20,
    max: 500,
    unit: "g",
  },
  {
    key: "sweetness",
    label: "Sweetness",
    type: "number",
    role: "feature",
    description: "Sweetness score from 1 to 10.",
    min: 1,
    max: 10,
  },
  {
    key: "crunch",
    label: "Crunch",
    type: "number",
    role: "feature",
    description: "Crunch score from 1 to 10.",
    min: 1,
    max: 10,
  },
  {
    key: "fruit",
    label: "Fruit",
    type: "category",
    role: "target",
    description: "Fruit class.",
    options: ["Apple", "Orange", "Banana"],
  },
];

const kmeansFields: TrainingField[] = [
  {
    key: "age",
    label: "Age",
    type: "number",
    role: "feature",
    description: "Customer age.",
    min: 12,
    max: 100,
  },
  {
    key: "annualSpendK",
    label: "Annual spend",
    type: "number",
    role: "feature",
    description: "Annual spend in lakh rupees.",
    min: 0,
    max: 300,
    unit: "lakh INR",
  },
  {
    key: "visitsPerMonth",
    label: "Monthly visits",
    type: "number",
    role: "feature",
    description: "Store or app visits per month.",
    min: 0,
    max: 100,
  },
];

const pcaFields: TrainingField[] = [
  {
    key: "dailySteps",
    label: "Daily steps",
    type: "number",
    role: "feature",
    description: "Average daily step count.",
    min: 0,
    max: 40000,
  },
  {
    key: "sleepHours",
    label: "Sleep",
    type: "number",
    role: "feature",
    description: "Average sleep per night.",
    min: 0,
    max: 16,
    step: 0.1,
    unit: "hours",
  },
  {
    key: "screenHours",
    label: "Screen time",
    type: "number",
    role: "feature",
    description: "Average recreational screen time per day.",
    min: 0,
    max: 18,
    step: 0.1,
    unit: "hours",
  },
];

const recommendationFields: TrainingField[] = [
  {
    key: "userName",
    label: "User",
    type: "text",
    role: "user",
    description: "Person who rated an item.",
  },
  {
    key: "itemName",
    label: "Item",
    type: "text",
    role: "item",
    description: "Course, product, or movie being rated.",
  },
  {
    key: "rating",
    label: "Rating",
    type: "number",
    role: "rating",
    description: "Rating from 1 to 5.",
    min: 1,
    max: 5,
    step: 0.5,
  },
];

const deepLearningFields: TrainingField[] = [
  {
    key: "temperature",
    label: "Temperature",
    type: "number",
    role: "feature",
    description: "Outdoor temperature.",
    min: -10,
    max: 55,
    unit: "C",
  },
  {
    key: "humidity",
    label: "Humidity",
    type: "number",
    role: "feature",
    description: "Humidity percentage.",
    min: 0,
    max: 100,
    unit: "%",
  },
  {
    key: "windKph",
    label: "Wind",
    type: "number",
    role: "feature",
    description: "Wind speed.",
    min: 0,
    max: 120,
    unit: "kph",
  },
  {
    key: "play",
    label: "Play outside",
    type: "category",
    role: "target",
    description: "Whether conditions are good enough to play outside.",
    options: yesNo,
  },
];

export const algorithms: AlgorithmDefinition[] = [
  defineAlgorithm(
    {
      slug: "linear-regression",
      name: "Linear Regression",
      shortName: "Linear",
      taskType: "regression",
      summary: "Predict a number by fitting the best straight-line relationship.",
      problem: "Estimate a home price from size, bedrooms, and age.",
      accent: "teal",
      fields: linearFields,
      predictionFields: linearFields.filter((field) => field.role === "feature"),
      targetField: "priceK",
      sampleRows: [
        { squareFeet: 850, bedrooms: 2, ageYears: 28, priceK: 210 },
        { squareFeet: 980, bedrooms: 2, ageYears: 18, priceK: 255 },
        { squareFeet: 1120, bedrooms: 3, ageYears: 35, priceK: 260 },
        { squareFeet: 1260, bedrooms: 3, ageYears: 12, priceK: 335 },
        { squareFeet: 1430, bedrooms: 3, ageYears: 8, priceK: 385 },
        { squareFeet: 1580, bedrooms: 3, ageYears: 24, priceK: 380 },
        { squareFeet: 1710, bedrooms: 4, ageYears: 16, priceK: 455 },
        { squareFeet: 1850, bedrooms: 4, ageYears: 10, priceK: 505 },
        { squareFeet: 1990, bedrooms: 4, ageYears: 7, priceK: 555 },
        { squareFeet: 2150, bedrooms: 4, ageYears: 22, priceK: 545 },
        { squareFeet: 2320, bedrooms: 4, ageYears: 5, priceK: 635 },
        { squareFeet: 2480, bedrooms: 5, ageYears: 14, priceK: 680 },
        { squareFeet: 2630, bedrooms: 5, ageYears: 9, priceK: 735 },
        { squareFeet: 2810, bedrooms: 5, ageYears: 4, priceK: 820 },
        { squareFeet: 2980, bedrooms: 5, ageYears: 18, priceK: 790 },
        { squareFeet: 3150, bedrooms: 5, ageYears: 6, priceK: 900 },
        { squareFeet: 3320, bedrooms: 6, ageYears: 11, priceK: 955 },
        { squareFeet: 3500, bedrooms: 6, ageYears: 3, priceK: 1075 },
        { squareFeet: 3710, bedrooms: 6, ageYears: 20, priceK: 1010 },
        { squareFeet: 3920, bedrooms: 6, ageYears: 2, priceK: 1190 },
      ],
    },
    trainLinearRegression,
    predictLinearRegression,
  ),
  defineAlgorithm(
    {
      slug: "logistic-regression",
      name: "Logistic Regression",
      shortName: "Logistic",
      taskType: "classification",
      summary: "Predict a yes/no outcome as a probability.",
      problem: "Estimate whether a student will pass from study habits.",
      accent: "indigo",
      fields: logisticFields,
      predictionFields: logisticFields.filter((field) => field.role === "feature"),
      targetField: "passed",
      sampleRows: [
        { studyHours: 2, attendance: 58, assignmentScore: 48, passed: "No" },
        { studyHours: 3, attendance: 62, assignmentScore: 55, passed: "No" },
        { studyHours: 4, attendance: 65, assignmentScore: 57, passed: "No" },
        { studyHours: 5, attendance: 70, assignmentScore: 64, passed: "No" },
        { studyHours: 6, attendance: 72, assignmentScore: 68, passed: "Yes" },
        { studyHours: 7, attendance: 75, assignmentScore: 70, passed: "Yes" },
        { studyHours: 8, attendance: 80, assignmentScore: 73, passed: "Yes" },
        { studyHours: 9, attendance: 82, assignmentScore: 76, passed: "Yes" },
        { studyHours: 10, attendance: 85, assignmentScore: 82, passed: "Yes" },
        { studyHours: 11, attendance: 88, assignmentScore: 86, passed: "Yes" },
        { studyHours: 1, attendance: 55, assignmentScore: 42, passed: "No" },
        { studyHours: 4, attendance: 77, assignmentScore: 61, passed: "No" },
        { studyHours: 6, attendance: 84, assignmentScore: 67, passed: "Yes" },
        { studyHours: 12, attendance: 91, assignmentScore: 90, passed: "Yes" },
        { studyHours: 3, attendance: 80, assignmentScore: 50, passed: "No" },
        { studyHours: 8, attendance: 69, assignmentScore: 69, passed: "Yes" },
        { studyHours: 5, attendance: 90, assignmentScore: 66, passed: "Yes" },
        { studyHours: 2, attendance: 76, assignmentScore: 45, passed: "No" },
        { studyHours: 9, attendance: 74, assignmentScore: 81, passed: "Yes" },
        { studyHours: 7, attendance: 66, assignmentScore: 62, passed: "No" },
      ],
    },
    trainLogisticRegression,
    predictLogisticRegression,
  ),
  defineAlgorithm(
    {
      slug: "decision-tree",
      name: "Decision Tree",
      shortName: "Tree",
      taskType: "classification",
      summary: "Split rows with simple questions until each group is mostly one class.",
      problem: "Decide whether a loan should be approved.",
      accent: "amber",
      fields: treeFields,
      predictionFields: treeFields.filter((field) => field.role === "feature"),
      targetField: "approved",
      sampleRows: [
        { creditScore: 610, incomeK: 42, debtRatio: 0.52, approved: "No" },
        { creditScore: 640, incomeK: 55, debtRatio: 0.45, approved: "No" },
        { creditScore: 690, incomeK: 72, debtRatio: 0.31, approved: "Yes" },
        { creditScore: 720, incomeK: 80, debtRatio: 0.28, approved: "Yes" },
        { creditScore: 580, incomeK: 38, debtRatio: 0.61, approved: "No" },
        { creditScore: 750, incomeK: 95, debtRatio: 0.22, approved: "Yes" },
        { creditScore: 700, incomeK: 64, debtRatio: 0.39, approved: "Yes" },
        { creditScore: 665, incomeK: 70, debtRatio: 0.48, approved: "No" },
        { creditScore: 780, incomeK: 120, debtRatio: 0.18, approved: "Yes" },
        { creditScore: 625, incomeK: 48, debtRatio: 0.57, approved: "No" },
        { creditScore: 710, incomeK: 58, debtRatio: 0.26, approved: "Yes" },
        { creditScore: 590, incomeK: 68, debtRatio: 0.54, approved: "No" },
        { creditScore: 735, incomeK: 88, debtRatio: 0.36, approved: "Yes" },
        { creditScore: 655, incomeK: 82, debtRatio: 0.51, approved: "No" },
        { creditScore: 805, incomeK: 135, debtRatio: 0.2, approved: "Yes" },
        { creditScore: 675, incomeK: 60, debtRatio: 0.42, approved: "No" },
        { creditScore: 760, incomeK: 74, debtRatio: 0.33, approved: "Yes" },
        { creditScore: 620, incomeK: 92, debtRatio: 0.58, approved: "No" },
        { creditScore: 790, incomeK: 110, debtRatio: 0.24, approved: "Yes" },
        { creditScore: 685, incomeK: 54, debtRatio: 0.46, approved: "No" },
      ],
    },
    trainDecisionTree,
    predictDecisionTree,
  ),
  defineAlgorithm(
    {
      slug: "svm",
      name: "Support Vector Machine",
      shortName: "SVM",
      taskType: "classification",
      summary: "Find the widest separating boundary between two classes.",
      problem: "Classify short messages as spam or not spam.",
      accent: "rose",
      fields: svmFields,
      predictionFields: svmFields.filter((field) => field.role === "feature"),
      targetField: "spam",
      sampleRows: [
        { wordCount: 45, linkCount: 0, urgentWords: 1, spam: "No" },
        { wordCount: 32, linkCount: 1, urgentWords: 0, spam: "No" },
        { wordCount: 22, linkCount: 3, urgentWords: 7, spam: "Yes" },
        { wordCount: 18, linkCount: 2, urgentWords: 6, spam: "Yes" },
        { wordCount: 80, linkCount: 0, urgentWords: 2, spam: "No" },
        { wordCount: 28, linkCount: 4, urgentWords: 8, spam: "Yes" },
        { wordCount: 64, linkCount: 1, urgentWords: 1, spam: "No" },
        { wordCount: 36, linkCount: 2, urgentWords: 5, spam: "Yes" },
        { wordCount: 92, linkCount: 0, urgentWords: 0, spam: "No" },
        { wordCount: 25, linkCount: 5, urgentWords: 10, spam: "Yes" },
        { wordCount: 70, linkCount: 0, urgentWords: 1, spam: "No" },
        { wordCount: 30, linkCount: 3, urgentWords: 9, spam: "Yes" },
        { wordCount: 55, linkCount: 1, urgentWords: 2, spam: "No" },
        { wordCount: 20, linkCount: 4, urgentWords: 11, spam: "Yes" },
        { wordCount: 110, linkCount: 0, urgentWords: 1, spam: "No" },
        { wordCount: 27, linkCount: 2, urgentWords: 6, spam: "Yes" },
        { wordCount: 58, linkCount: 0, urgentWords: 0, spam: "No" },
        { wordCount: 34, linkCount: 4, urgentWords: 7, spam: "Yes" },
        { wordCount: 73, linkCount: 1, urgentWords: 1, spam: "No" },
        { wordCount: 24, linkCount: 5, urgentWords: 12, spam: "Yes" },
      ],
    },
    trainSvm,
    predictSvm,
  ),
  defineAlgorithm(
    {
      slug: "knn",
      name: "K-Nearest Neighbor",
      shortName: "KNN",
      taskType: "classification",
      summary: "Predict by looking at the most similar stored examples.",
      problem: "Classify fruit from weight, sweetness, and crunch.",
      accent: "emerald",
      fields: knnFields,
      predictionFields: knnFields.filter((field) => field.role === "feature"),
      targetField: "fruit",
      sampleRows: [
        { weightG: 150, sweetness: 6, crunch: 8, fruit: "Apple" },
        { weightG: 170, sweetness: 7, crunch: 7, fruit: "Apple" },
        { weightG: 135, sweetness: 8, crunch: 3, fruit: "Banana" },
        { weightG: 125, sweetness: 9, crunch: 2, fruit: "Banana" },
        { weightG: 190, sweetness: 7, crunch: 4, fruit: "Orange" },
        { weightG: 210, sweetness: 8, crunch: 3, fruit: "Orange" },
        { weightG: 160, sweetness: 5, crunch: 9, fruit: "Apple" },
        { weightG: 118, sweetness: 8, crunch: 2, fruit: "Banana" },
        { weightG: 205, sweetness: 6, crunch: 4, fruit: "Orange" },
        { weightG: 145, sweetness: 6, crunch: 8, fruit: "Apple" },
        { weightG: 130, sweetness: 9, crunch: 3, fruit: "Banana" },
        { weightG: 220, sweetness: 7, crunch: 5, fruit: "Orange" },
        { weightG: 155, sweetness: 5, crunch: 8, fruit: "Apple" },
        { weightG: 122, sweetness: 8, crunch: 1, fruit: "Banana" },
        { weightG: 198, sweetness: 8, crunch: 4, fruit: "Orange" },
        { weightG: 168, sweetness: 6, crunch: 9, fruit: "Apple" },
        { weightG: 140, sweetness: 9, crunch: 2, fruit: "Banana" },
        { weightG: 215, sweetness: 7, crunch: 4, fruit: "Orange" },
        { weightG: 152, sweetness: 6, crunch: 7, fruit: "Apple" },
        { weightG: 128, sweetness: 8, crunch: 2, fruit: "Banana" },
      ],
    },
    trainKnn,
    predictKnn,
  ),
  defineAlgorithm(
    {
      slug: "k-means",
      name: "K-Means Clustering",
      shortName: "K-Means",
      taskType: "clustering",
      summary: "Group unlabeled rows around moving center points.",
      problem: "Segment customers from spending and visit behavior.",
      accent: "cyan",
      fields: kmeansFields,
      predictionFields: kmeansFields,
      sampleRows: [
        { age: 22, annualSpendK: 8, visitsPerMonth: 14 },
        { age: 24, annualSpendK: 10, visitsPerMonth: 16 },
        { age: 27, annualSpendK: 12, visitsPerMonth: 12 },
        { age: 31, annualSpendK: 18, visitsPerMonth: 10 },
        { age: 35, annualSpendK: 26, visitsPerMonth: 7 },
        { age: 38, annualSpendK: 31, visitsPerMonth: 6 },
        { age: 42, annualSpendK: 45, visitsPerMonth: 5 },
        { age: 45, annualSpendK: 55, visitsPerMonth: 4 },
        { age: 48, annualSpendK: 62, visitsPerMonth: 5 },
        { age: 51, annualSpendK: 70, visitsPerMonth: 3 },
        { age: 29, annualSpendK: 16, visitsPerMonth: 13 },
        { age: 33, annualSpendK: 21, visitsPerMonth: 9 },
        { age: 58, annualSpendK: 88, visitsPerMonth: 2 },
        { age: 61, annualSpendK: 94, visitsPerMonth: 3 },
        { age: 64, annualSpendK: 105, visitsPerMonth: 2 },
        { age: 26, annualSpendK: 11, visitsPerMonth: 15 },
        { age: 44, annualSpendK: 52, visitsPerMonth: 4 },
        { age: 57, annualSpendK: 86, visitsPerMonth: 3 },
        { age: 36, annualSpendK: 28, visitsPerMonth: 8 },
        { age: 63, annualSpendK: 101, visitsPerMonth: 1 },
      ],
    },
    trainKMeans,
    predictKMeans,
  ),
  defineAlgorithm(
    {
      slug: "pca",
      name: "Principal Component Analysis (PCA)",
      shortName: "PCA",
      taskType: "dimensionality-reduction",
      summary: "Reduce several numeric columns into the strongest summary axes.",
      problem: "Project wellness behavior data into PC1 and PC2.",
      accent: "sky",
      fields: pcaFields,
      predictionFields: pcaFields,
      sampleRows: [
        { dailySteps: 4200, sleepHours: 5.8, screenHours: 7.2 },
        { dailySteps: 5100, sleepHours: 6.1, screenHours: 6.5 },
        { dailySteps: 6200, sleepHours: 6.6, screenHours: 5.8 },
        { dailySteps: 7800, sleepHours: 7.1, screenHours: 4.8 },
        { dailySteps: 9100, sleepHours: 7.4, screenHours: 3.9 },
        { dailySteps: 10300, sleepHours: 7.8, screenHours: 3.4 },
        { dailySteps: 3600, sleepHours: 5.4, screenHours: 8.1 },
        { dailySteps: 6900, sleepHours: 6.9, screenHours: 5.1 },
        { dailySteps: 11200, sleepHours: 8.0, screenHours: 2.8 },
        { dailySteps: 8400, sleepHours: 7.2, screenHours: 4.3 },
        { dailySteps: 4700, sleepHours: 5.9, screenHours: 7.4 },
        { dailySteps: 7300, sleepHours: 6.8, screenHours: 5.0 },
        { dailySteps: 9800, sleepHours: 7.6, screenHours: 3.6 },
        { dailySteps: 12100, sleepHours: 8.2, screenHours: 2.5 },
        { dailySteps: 5600, sleepHours: 6.3, screenHours: 6.2 },
        { dailySteps: 8800, sleepHours: 7.0, screenHours: 4.2 },
        { dailySteps: 3900, sleepHours: 5.5, screenHours: 8.4 },
        { dailySteps: 10700, sleepHours: 7.9, screenHours: 3.1 },
        { dailySteps: 6500, sleepHours: 6.7, screenHours: 5.6 },
        { dailySteps: 11800, sleepHours: 8.1, screenHours: 2.7 },
      ],
    },
    trainPca,
    predictPca,
  ),
  defineAlgorithm(
    {
      slug: "recommendation",
      name: "Recommendation System",
      shortName: "Recommend",
      taskType: "recommendation",
      summary: "Predict what a user may like from similar item ratings.",
      problem: "Estimate a user rating for a course or product.",
      accent: "violet",
      fields: recommendationFields,
      predictionFields: recommendationFields.filter(
        (field) => field.role === "user" || field.role === "item",
      ),
      sampleRows: [
        { userName: "Asha", itemName: "AI Basics", rating: 5 },
        { userName: "Asha", itemName: "Data Viz", rating: 4 },
        { userName: "Asha", itemName: "Python Pro", rating: 5 },
        { userName: "Ben", itemName: "AI Basics", rating: 4 },
        { userName: "Ben", itemName: "Data Viz", rating: 5 },
        { userName: "Ben", itemName: "Cloud 101", rating: 2 },
        { userName: "Cara", itemName: "Python Pro", rating: 5 },
        { userName: "Cara", itemName: "AI Basics", rating: 5 },
        { userName: "Cara", itemName: "Cloud 101", rating: 3 },
        { userName: "Dev", itemName: "Data Viz", rating: 4 },
        { userName: "Dev", itemName: "Cloud 101", rating: 2 },
        { userName: "Dev", itemName: "SQL Lab", rating: 5 },
        { userName: "Ema", itemName: "SQL Lab", rating: 5 },
        { userName: "Ema", itemName: "Cloud 101", rating: 4 },
        { userName: "Ema", itemName: "Data Viz", rating: 3 },
        { userName: "Fai", itemName: "Python Pro", rating: 4 },
        { userName: "Fai", itemName: "AI Basics", rating: 5 },
        { userName: "Fai", itemName: "SQL Lab", rating: 4 },
        { userName: "Gia", itemName: "Cloud 101", rating: 5 },
        { userName: "Gia", itemName: "SQL Lab", rating: 4 },
      ],
    },
    trainRecommendation,
    predictRecommendation,
  ),
  defineAlgorithm(
    {
      slug: "deep-learning",
      name: "Deep Learning",
      shortName: "Neural Net",
      taskType: "classification",
      summary: "Use layers of learned weights to model flexible patterns.",
      problem: "Predict whether weather conditions are good for outdoor play.",
      accent: "slate",
      fields: deepLearningFields,
      predictionFields: deepLearningFields.filter((field) => field.role === "feature"),
      targetField: "play",
      sampleRows: [
        { temperature: 32, humidity: 82, windKph: 18, play: "No" },
        { temperature: 25, humidity: 65, windKph: 10, play: "Yes" },
        { temperature: 20, humidity: 55, windKph: 8, play: "Yes" },
        { temperature: 36, humidity: 70, windKph: 22, play: "No" },
        { temperature: 28, humidity: 60, windKph: 12, play: "Yes" },
        { temperature: 18, humidity: 78, windKph: 30, play: "No" },
        { temperature: 24, humidity: 58, windKph: 14, play: "Yes" },
        { temperature: 34, humidity: 88, windKph: 16, play: "No" },
        { temperature: 21, humidity: 62, windKph: 9, play: "Yes" },
        { temperature: 30, humidity: 72, windKph: 28, play: "No" },
        { temperature: 27, humidity: 66, windKph: 11, play: "Yes" },
        { temperature: 16, humidity: 85, windKph: 34, play: "No" },
        { temperature: 23, humidity: 50, windKph: 7, play: "Yes" },
        { temperature: 38, humidity: 75, windKph: 20, play: "No" },
        { temperature: 26, humidity: 57, windKph: 13, play: "Yes" },
        { temperature: 19, humidity: 90, windKph: 24, play: "No" },
        { temperature: 29, humidity: 61, windKph: 15, play: "Yes" },
        { temperature: 35, humidity: 80, windKph: 26, play: "No" },
        { temperature: 22, humidity: 54, windKph: 6, play: "Yes" },
        { temperature: 31, humidity: 76, windKph: 25, play: "No" },
      ],
    },
    trainDeepLearning,
    predictDeepLearning,
  ),
];

export const algorithmCatalog = algorithms.map(
  ({ slug, name, shortName, taskType, summary, problem, accent }) => ({
    slug,
    name,
    shortName,
    taskType,
    summary,
    problem,
    accent,
  }),
);

export function getAlgorithm(slug: string): AlgorithmDefinition | undefined {
  return algorithms.find((algorithm) => algorithm.slug === slug);
}

export function getAlgorithmSlugs(): AlgorithmSlug[] {
  return algorithms.map((algorithm) => algorithm.slug);
}

function beginnerSections(
  core: AlgorithmCore,
  context: ExplanationContext,
): LearningSection[] {
  const dataSource =
    context.source === "user"
      ? "your entered rows"
      : "the bundled sample rows for this algorithm";
  const target = core.fields.find((field) => field.role === "target");
  const features = core.fields.filter((field) => field.role === "feature");
  const rowsLabel = `${context.rows.length} rows from ${dataSource}`;

  const base: LearningSection[] = [
    {
      title: "What the model is trying to learn",
      body: `${core.name} is using ${rowsLabel}. The learning task is: ${core.problem}`,
      bullets: [
        target
          ? `Input columns are ${features.map((field) => field.label).join(", ")}. The answer column is ${target.label}.`
          : `Input columns are ${features.map((field) => field.label).join(", ")} and there is no answer column.`,
        context.trainResult
          ? context.trainResult.summary
          : "Training has not run yet, so this explanation describes what will happen when you train.",
      ],
    },
    {
      title: "How rows become model input",
      body: "Each table row is converted into a numeric vector. Number fields stay numeric, and category fields are mapped to small class codes.",
      bullets: [
        "The app validates ranges before training so incorrect values do not silently affect the model.",
        "When the table is blank, placeholders are only hints and the bundled sample rows are used explicitly.",
      ],
    },
  ];

  return [...base, ...algorithmSpecificLearning(core.slug)];
}

function algorithmSpecificLearning(slug: AlgorithmSlug): LearningSection[] {
  const copy: Record<AlgorithmSlug, LearningSection[]> = {
    "linear-regression": [
      {
        title: "How the prediction is produced",
        body: "The model learns one weight for each feature and a bias. Prediction is the weighted sum of the input values.",
        bullets: ["A positive weight pushes the price up.", "A negative weight pushes the price down."],
      },
    ],
    "logistic-regression": [
      {
        title: "How the prediction is produced",
        body: "The model first calculates a score, then passes it through the sigmoid curve so the output becomes a probability from 0 to 1.",
        bullets: ["Probability above 0.5 becomes Yes.", "Probability below 0.5 becomes No."],
      },
    ],
    "decision-tree": [
      {
        title: "How the prediction is produced",
        body: "The tree asks yes/no style split questions such as whether a feature is above a threshold, then follows the branch to a leaf.",
        bullets: ["Leaves store the most common class in that group.", "Small trees are easy to explain but can miss subtle patterns."],
      },
    ],
    svm: [
      {
        title: "How the prediction is produced",
        body: "The SVM draws a boundary and checks which side the new point lands on.",
        bullets: ["Rows closest to the boundary are support vectors.", "The margin shows how far the point is from the boundary."],
      },
    ],
    knn: [
      {
        title: "How the prediction is produced",
        body: "KNN does not learn weights. It stores rows, finds the closest examples, and lets them vote.",
        bullets: ["Feature scaling matters because distance drives the prediction.", "A larger K is smoother but less sensitive to local detail."],
      },
    ],
    "k-means": [
      {
        title: "How the clusters are produced",
        body: "K-Means starts with center points, assigns each row to the nearest center, then moves centers to the average of their assigned rows.",
        bullets: ["There are no labels during training.", "Cluster numbers are names, not rankings."],
      },
    ],
    pca: [
      {
        title: "How the projection is produced",
        body: "PCA standardizes each numeric column, rotates the coordinate system, and keeps the directions where the rows vary the most.",
        bullets: [
          "PC1 captures the largest pattern of variation in the table.",
          "PC2 captures the next largest independent pattern.",
          "PCA is unsupervised, so there is no target or answer column.",
        ],
      },
    ],
    recommendation: [
      {
        title: "How the recommendation is produced",
        body: "The recommender compares item rating patterns. If a user liked similar items, those ratings influence the predicted score.",
        bullets: ["Cosine similarity measures whether two items are liked by similar users.", "If there is not enough overlap, the app falls back to an average rating."],
      },
    ],
    "deep-learning": [
      {
        title: "How the prediction is produced",
        body: "The neural network sends inputs through a hidden layer, applies activations, then outputs a probability.",
        bullets: ["Weights update over many epochs.", "Hidden units can combine features in flexible ways."],
      },
    ],
  };

  return copy[slug];
}

function mathSections(
  core: AlgorithmCore,
  context: ExplanationContext,
): MathLearningSection[] {
  const sourceLabel =
    context.source === "user" ? "your entered dataset" : "the sample fallback dataset";
  const firstRow = context.rows[0] ?? {};
  const features = core.fields.filter((field) => field.role === "feature");
  const target = core.fields.find((field) => field.role === "target");

  const shared: MathLearningSection = {
    title: "Dataset used in this explanation",
    body: `The formulas below are connected to ${context.rows.length} rows from ${sourceLabel}. The first active row is shown as readable values, not raw code.`,
    bullets: rowBullets(core.fields, firstRow),
  };

  const bySlug: Record<AlgorithmSlug, MathLearningSection[]> = {
    "linear-regression": [
      shared,
      {
        title: "Hypothesis and loss",
        body: "Linear regression predicts a numeric value with a weighted sum, then minimizes mean squared error.",
        formulas: [
          { label: "Hypothesis", latex: "\\hat{y}=w_1x_1+w_2x_2+\\cdots+w_nx_n+b" },
          {
            label: "Active row substitution",
            latex: `\\hat{y}=w_1(${latexValue(firstRow.squareFeet)})+w_2(${latexValue(firstRow.bedrooms)})+w_3(${latexValue(firstRow.ageYears)})+b`,
          },
          ...linearLearnedFormula(context, features, target),
          { label: "Mean squared error", latex: "MSE=\\frac{1}{m}\\sum_{i=1}^{m}(y_i-\\hat{y}_i)^2" },
          { label: "Gradient step", latex: "w_j := w_j-\\alpha\\frac{\\partial MSE}{\\partial w_j}" },
        ],
      },
    ],
    "logistic-regression": [
      shared,
      {
        title: "Sigmoid probability",
        body: "Logistic regression turns a linear score into a probability, then optimizes cross-entropy.",
        formulas: [
          { label: "Score", latex: "z=w\\cdot x+b" },
          {
            label: "Active row score",
            latex: `z=w_1(${latexValue(firstRow.studyHours)})+w_2(${latexValue(firstRow.attendance)})+w_3(${latexValue(firstRow.assignmentScore)})+b`,
          },
          ...logisticLearnedFormula(context, features),
          { label: "Sigmoid", latex: "\\sigma(z)=\\frac{1}{1+e^{-z}}" },
          { label: "Cross entropy", latex: "L=-y\\log(p)-(1-y)\\log(1-p)" },
        ],
      },
    ],
    "decision-tree": [
      shared,
      {
        title: "Split quality",
        body: "The tree searches for splits that make child groups purer than the parent group.",
        formulas: [
          {
            label: "Active row vector",
            latex: `x=(${featureVectorLatex(features, firstRow)})`,
          },
          { label: "Gini impurity", latex: "Gini=1-\\sum_{k=1}^{K}p_k^2" },
          { label: "Information gain", latex: "Gain=Impurity(parent)-\\sum_j\\frac{n_j}{n}Impurity(child_j)" },
        ],
      },
    ],
    svm: [
      shared,
      {
        title: "Margin and hinge loss",
        body: "The SVM prefers a boundary that separates classes while keeping points far from the decision line.",
        formulas: [
          { label: "Hyperplane", latex: "w\\cdot x+b=0" },
          {
            label: "Active row score",
            latex: `f(x)=w\\cdot(${featureVectorLatex(features, firstRow)})+b`,
          },
          { label: "Margin", latex: "\\frac{2}{\\lVert w\\rVert}" },
          { label: "Hinge loss", latex: "\\max(0,1-y(w\\cdot x+b))" },
        ],
      },
    ],
    knn: [
      shared,
      {
        title: "Distance and voting",
        body: "KNN measures distance from the prediction point to stored rows, then votes among the nearest rows.",
        formulas: [
          {
            label: "Active point",
            latex: `q=(${featureVectorLatex(features, firstRow)})`,
          },
          { label: "Euclidean distance", latex: "d(x,q)=\\sqrt{\\sum_{j=1}^{n}(x_j-q_j)^2}" },
          { label: "Classification vote", latex: "\\hat{y}=mode(y_1,y_2,\\ldots,y_k)" },
        ],
      },
    ],
    "k-means": [
      shared,
      {
        title: "Assignment and centroid update",
        body: "K-Means alternates between assigning rows to centers and moving each center to the average of its assigned rows.",
        formulas: [
          {
            label: "Active customer point",
            latex: `x_i=(${featureVectorLatex(features, firstRow)})`,
          },
          ...kmeansCentroidFormula(context),
          { label: "Assignment", latex: "c_i=\\arg\\min_k\\lVert x_i-\\mu_k\\rVert^2" },
          { label: "Centroid update", latex: "\\mu_k=\\frac{1}{|C_k|}\\sum_{x_i\\in C_k}x_i" },
          { label: "Inertia", latex: "\\sum_i\\lVert x_i-\\mu_{c_i}\\rVert^2" },
        ],
      },
    ],
    pca: [
      shared,
      {
        title: "Principal components and projection",
        body: "PCA standardizes the active dataset, builds a covariance matrix, finds eigenvectors, and projects each row onto the top components.",
        formulas: [
          {
            label: "Active input vector",
            latex: `x=(${featureVectorLatex(features, firstRow)})`,
          },
          { label: "Column standardization", latex: "z_j=\\frac{x_j-\\mu_j}{\\sigma_j}" },
          { label: "Covariance matrix", latex: "C=\\frac{1}{m-1}Z^TZ" },
          { label: "Principal component", latex: "Cv_k=\\lambda_kv_k" },
          ...pcaVarianceFormula(context),
          { label: "Projection score", latex: "PC_k=z\\cdot v_k" },
        ],
      },
    ],
    recommendation: [
      shared,
      {
        title: "Item similarity and weighted score",
        body: "The recommender compares item vectors across users and predicts a score from ratings on similar items.",
        formulas: [
          {
            label: "Active rating row",
            latex: `r_{\\text{${textLatex(firstRow.userName)}} , \\text{${textLatex(firstRow.itemName)}}}=${latexValue(firstRow.rating)}`,
          },
          { label: "Cosine similarity", latex: "sim(a,b)=\\frac{a\\cdot b}{\\lVert a\\rVert\\lVert b\\rVert}" },
          { label: "Predicted rating", latex: "\\hat{r}_{u,i}=\\frac{\\sum_j sim(i,j)r_{u,j}}{\\sum_j |sim(i,j)|}" },
        ],
      },
    ],
    "deep-learning": [
      shared,
      {
        title: "Forward pass and backpropagation",
        body: "A small neural network composes layers of weights and activations, then adjusts weights from the loss gradient.",
        formulas: [
          {
            label: "Active input vector",
            latex: `x=(${featureVectorLatex(features, firstRow)})`,
          },
          { label: "Hidden layer", latex: "h=ReLU(W_1x+b_1)" },
          { label: "Output", latex: "\\hat{y}=\\sigma(W_2h+b_2)" },
          { label: "Weight update", latex: "W:=W-\\alpha\\frac{\\partial L}{\\partial W}" },
        ],
      },
    ],
  };

  return bySlug[core.slug];
}

function rowBullets(fields: TrainingField[], row: DataRow): string[] {
  return fields
    .filter((field) => row[field.key] !== undefined)
    .map((field) => `${field.label}: ${readableValue(field, row[field.key])}`);
}

function readableValue(field: TrainingField, value: string | number): string {
  const suffix = field.unit ? ` ${field.unit}` : "";
  return `${value}${suffix}`;
}

function latexValue(value: unknown): string {
  if (typeof value === "number") {
    return formatNumber(value, 2).replace(/,/g, "");
  }
  return `\\text{${textLatex(value)}}`;
}

function textLatex(value: unknown): string {
  return String(value ?? "value").replace(/[\\{}]/g, "");
}

function featureVectorLatex(fields: TrainingField[], row: DataRow): string {
  return fields.map((field) => latexValue(row[field.key])).join(", ");
}

function linearLearnedFormula(
  context: ExplanationContext,
  features: TrainingField[],
  target?: TrainingField,
): FormulaLine[] {
  if (context.trainResult?.algorithmSlug !== "linear-regression") return [];
  const payload = context.trainResult.model.payload as { weights?: number[] };
  const weights = payload.weights;
  if (!weights || weights.length < features.length + 1) return [];
  const terms = features
    .map((field, index) => `${formatNumber(weights[index], 3)}x_${index + 1}`)
    .join("+")
    .replace(/\+-/g, "-");
  const bias = formatNumber(weights[features.length], 3);
  return [
    {
      label: "Learned model after training",
      latex: `\\hat{${target?.label ?? "y"}}=${terms}+${bias}`.replace(/\+-/g, "-"),
    },
  ];
}

function logisticLearnedFormula(
  context: ExplanationContext,
  features: TrainingField[],
): FormulaLine[] {
  if (context.trainResult?.algorithmSlug !== "logistic-regression") return [];
  const payload = context.trainResult.model.payload as {
    weights?: number[];
    bias?: number;
  };
  if (!payload.weights || payload.bias === undefined) return [];
  const terms = features
    .map((_, index) => `${formatNumber(payload.weights?.[index] ?? 0, 3)}x_${index + 1}`)
    .join("+")
    .replace(/\+-/g, "-");
  return [
    {
      label: "Learned logit after training",
      latex: `z=${terms}+${formatNumber(payload.bias, 3)}`.replace(/\+-/g, "-"),
    },
  ];
}

function kmeansCentroidFormula(
  context: ExplanationContext,
): FormulaLine[] {
  if (context.trainResult?.algorithmSlug !== "k-means") return [];
  const payload = context.trainResult.model.payload as {
    result?: { centroids?: number[][] };
  };
  const firstCentroid = payload.result?.centroids?.[0];
  if (!firstCentroid) return [];
  return [
    {
      label: "First learned centroid",
      latex: `\\mu_1=(${firstCentroid.map((value) => formatNumber(value, 2)).join(", ")})`,
    },
  ];
}

function pcaVarianceFormula(
  context: ExplanationContext,
): FormulaLine[] {
  if (context.trainResult?.algorithmSlug !== "pca") return [];
  const payload = context.trainResult.model.payload as {
    explainedVariance?: number[];
  };
  const explained = payload.explainedVariance;
  if (!explained || explained.length < 2) return [];

  return [
    {
      label: "Learned explained variance",
      latex: `PC_1=${formatNumber(explained[0] * 100, 1)}\\%,\\quad PC_2=${formatNumber(explained[1] * 100, 1)}\\%`,
    },
  ];
}
