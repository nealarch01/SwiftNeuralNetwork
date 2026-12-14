import Foundation

/// A single labeled training or evaluation example.
public struct DataSample: Codable, Equatable, Hashable, Identifiable, Sendable {
  public let id: Int
  public let inputs: [Double]
  public let targets: [Double]

  public init(id: Int, inputs: [Double], targets: [Double]) {
    self.id = id
    self.inputs = inputs
    self.targets = targets
  }
}

/// The machine learning task type represented by a dataset.
public enum DatasetTaskKind: Codable, Equatable, Hashable, Sendable {
  case binaryClassification(positiveLabel: String, negativeLabel: String)
  case multiClassClassification(labels: [String])
  case regression

  public var displayName: String {
    switch self {
    case .binaryClassification:
      return "Binary Classification"
    case .multiClassClassification(let labels):
      return "\(labels.count)-Class Classification"
    case .regression:
      return "Regression"
    }
  }
}

/// How the dataset is best visualized in the inspector UI.
public enum DatasetVisualizationKind: String, Codable, Equatable, Hashable, Sendable {
  /// 2D feature space with decision boundary heatmap & scatter plot.
  case plane2D
  /// 1D input curve with true points vs predicted curve.
  case curve1D
  /// Higher-dimensional or discrete tabular data.
  case tabular
}

/// Origin of a dataset (bundled JSON file vs synthetic generator vs imported file).
public enum DatasetSourceKind: String, Codable, Equatable, Hashable, Sendable {
  case bundledFixture
  case synthetic
  case imported
}

/// A labeled dataset with metadata for training, evaluation, and visualization.
public struct Dataset: Codable, Equatable, Hashable, Identifiable, Sendable {
  public let id: String
  public let name: String
  public let summary: String
  public let source: DatasetSourceKind
  public let taskKind: DatasetTaskKind
  public let visualizationKind: DatasetVisualizationKind
  public let featureNames: [String]
  public let targetNames: [String]
  public let recommendedHiddenLayers: [Int]
  public let recommendedLearningRate: Double
  public let recommendedEpochs: Int
  public let recommendBiasInput: Bool
  public let samples: [DataSample]

  public init(
    id: String,
    name: String,
    summary: String,
    source: DatasetSourceKind,
    taskKind: DatasetTaskKind,
    visualizationKind: DatasetVisualizationKind,
    featureNames: [String],
    targetNames: [String],
    recommendedHiddenLayers: [Int],
    recommendedLearningRate: Double,
    recommendedEpochs: Int,
    recommendBiasInput: Bool,
    samples: [DataSample]
  ) {
    self.id = id
    self.name = name
    self.summary = summary
    self.source = source
    self.taskKind = taskKind
    self.visualizationKind = visualizationKind
    self.featureNames = featureNames
    self.targetNames = targetNames
    self.recommendedHiddenLayers = recommendedHiddenLayers
    self.recommendedLearningRate = recommendedLearningRate
    self.recommendedEpochs = recommendedEpochs
    self.recommendBiasInput = recommendBiasInput
    self.samples = samples
  }

  public var inputCount: Int { featureNames.count }
  public var outputCount: Int { targetNames.count }

  public var inputs: [[Double]] { samples.map(\.inputs) }
  public var targets: [[Double]] { samples.map(\.targets) }

  /// Returns a copy of this dataset with a constant `1.0` feature appended to every input row.
  ///
  /// Useful as an input-layer bias stand-in while `Layer` does not yet store explicit bias weights.
  public func appendingBiasFeature() -> Dataset {
    Dataset(
      id: id,
      name: name,
      summary: summary,
      source: source,
      taskKind: taskKind,
      visualizationKind: visualizationKind,
      featureNames: featureNames + ["bias (1.0)"],
      targetNames: targetNames,
      recommendedHiddenLayers: recommendedHiddenLayers,
      recommendedLearningRate: recommendedLearningRate,
      recommendedEpochs: recommendedEpochs,
      recommendBiasInput: recommendBiasInput,
      samples: samples.map {
        DataSample(id: $0.id, inputs: $0.inputs + [1.0], targets: $0.targets)
      }
    )
  }

  /// Deterministically shuffles and splits the dataset into training and test subsets.
  ///
  /// For tiny datasets (<= 16 samples, e.g. truth tables like XOR or 2-bit adder),
  /// if `trainRatio >= 1.0` or if splitting would leave 0 test samples, both splits
  /// fall back gracefully so training and evaluation still work.
  public func split(trainRatio: Double, seed: UInt64) -> DatasetSplit {
    var rng = SeededRandomNumberGenerator(seed: seed)
    var shuffled = samples
    shuffled.shuffle(using: &rng)

    let clampedRatio = min(max(trainRatio, 0.1), 1.0)
    let trainCount = max(1, min(shuffled.count, Int((Double(shuffled.count) * clampedRatio).rounded())))

    let trainSamples = Array(shuffled.prefix(trainCount))
    let testSamples = trainCount < shuffled.count
      ? Array(shuffled.dropFirst(trainCount))
      : trainSamples

    return DatasetSplit(
      dataset: self,
      train: trainSamples,
      test: testSamples,
      usesSharedEvaluationSet: trainCount >= shuffled.count
    )
  }
}

/// A train/test split derived from a ``Dataset``.
public struct DatasetSplit: Equatable, Sendable {
  public let dataset: Dataset
  public let train: [DataSample]
  public let test: [DataSample]
  /// True when the dataset is too small (or ratio is 1.0) so test evaluates on the same rows as train.
  public let usesSharedEvaluationSet: Bool

  public var trainInputs: [[Double]] { train.map(\.inputs) }
  public var trainTargets: [[Double]] { train.map(\.targets) }
  public var testInputs: [[Double]] { test.map(\.inputs) }
  public var testTargets: [[Double]] { test.map(\.targets) }
}
