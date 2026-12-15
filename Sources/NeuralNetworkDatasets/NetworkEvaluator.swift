import Foundation
import NeuralNetwork

/// Evaluation metrics for a ``NeuralNetwork`` over a set of labeled samples.
public struct EvaluationMetrics: Equatable, Sendable {
  /// Mean squared error across all samples and outputs.
  public let mse: Double
  /// Root mean squared error (`sqrt(mse)`).
  public var rmse: Double { sqrt(mse) }
  /// Mean absolute error across all samples and outputs.
  public let mae: Double
  /// Classification accuracy in `0...1`, or `nil` for regression tasks.
  public let accuracy: Double?
  /// Confusion matrix `[actualClass][predictedClass]`, or `nil` for regression tasks.
  public let confusionMatrix: [[Int]]?
  /// Number of samples evaluated.
  public let sampleCount: Int

  public init(
    mse: Double,
    mae: Double,
    accuracy: Double?,
    confusionMatrix: [[Int]]?,
    sampleCount: Int
  ) {
    self.mse = mse
    self.mae = mae
    self.accuracy = accuracy
    self.confusionMatrix = confusionMatrix
    self.sampleCount = sampleCount
  }
}

/// Per-sample prediction record for tabular inspection.
public struct SamplePrediction: Identifiable, Equatable, Sendable {
  public let id: Int
  public let sample: DataSample
  public let predicted: [Double]
  public let squaredError: Double
  public let isCorrect: Bool?
  public let isTestSample: Bool

  public init(
    sample: DataSample,
    predicted: [Double],
    squaredError: Double,
    isCorrect: Bool?,
    isTestSample: Bool
  ) {
    self.id = sample.id
    self.sample = sample
    self.predicted = predicted
    self.squaredError = squaredError
    self.isCorrect = isCorrect
    self.isTestSample = isTestSample
  }
}

/// Computes error and accuracy metrics for a ``NeuralNetwork``.
public enum NetworkEvaluator {
  public static func evaluate(
    network: NeuralNetwork,
    samples: [DataSample],
    taskKind: DatasetTaskKind,
    appendBiasInput: Bool = false
  ) throws -> EvaluationMetrics {
    guard !samples.isEmpty else {
      return EvaluationMetrics(mse: 0, mae: 0, accuracy: nil, confusionMatrix: nil, sampleCount: 0)
    }

    var totalSquaredError = 0.0
    var totalAbsoluteError = 0.0
    var totalElements = 0
    var correctCount = 0

    var confusion: [[Int]]?
    switch taskKind {
    case .binaryClassification:
      confusion = Array(repeating: Array(repeating: 0, count: 2), count: 2)
    case .multiClassClassification(let labels):
      let count = labels.count
      confusion = Array(repeating: Array(repeating: 0, count: count), count: count)
    case .regression:
      confusion = nil
    }

    for sample in samples {
      let input = appendBiasInput ? sample.inputs + [1.0] : sample.inputs
      let predicted = try network.predict(input)

      for (pred, target) in zip(predicted, sample.targets) {
        let diff = pred - target
        totalSquaredError += diff * diff
        totalAbsoluteError += abs(diff)
        totalElements += 1
      }

      switch taskKind {
      case .binaryClassification:
        let actualClass = (sample.targets.first ?? 0.0) >= 0.5 ? 1 : 0
        let predictedClass = (predicted.first ?? 0.0) >= 0.5 ? 1 : 0
        if actualClass == predictedClass {
          correctCount += 1
        }
        confusion?[actualClass][predictedClass] += 1

      case .multiClassClassification(let labels):
        let actualClass = argmax(sample.targets)
        let predictedClass = argmax(predicted)
        if actualClass == predictedClass {
          correctCount += 1
        }
        if actualClass < labels.count && predictedClass < labels.count {
          confusion?[actualClass][predictedClass] += 1
        }

      case .regression:
        break
      }
    }

    let mse = totalElements > 0 ? totalSquaredError / Double(totalElements) : 0.0
    let mae = totalElements > 0 ? totalAbsoluteError / Double(totalElements) : 0.0
    let accuracy: Double? = switch taskKind {
    case .binaryClassification, .multiClassClassification:
      Double(correctCount) / Double(samples.count)
    case .regression:
      nil
    }

    return EvaluationMetrics(
      mse: mse,
      mae: mae,
      accuracy: accuracy,
      confusionMatrix: confusion,
      sampleCount: samples.count
    )
  }

  public static func predictions(
    network: NeuralNetwork,
    samples: [DataSample],
    taskKind: DatasetTaskKind,
    appendBiasInput: Bool = false,
    isTestSample: Bool
  ) throws -> [SamplePrediction] {
    try samples.map { sample in
      let input = appendBiasInput ? sample.inputs + [1.0] : sample.inputs
      let predicted = try network.predict(input)
      let sqError = zip(predicted, sample.targets).reduce(0.0) { acc, pair in
        let d = pair.0 - pair.1
        return acc + d * d
      } / Double(max(1, sample.targets.count))

      let isCorrect: Bool? = switch taskKind {
      case .binaryClassification:
        ((sample.targets.first ?? 0.0) >= 0.5) == ((predicted.first ?? 0.0) >= 0.5)
      case .multiClassClassification:
        argmax(sample.targets) == argmax(predicted)
      case .regression:
        nil
      }

      return SamplePrediction(
        sample: sample,
        predicted: predicted,
        squaredError: sqError,
        isCorrect: isCorrect,
        isTestSample: isTestSample
      )
    }
  }

  public static func argmax(_ values: [Double]) -> Int {
    guard var bestValue = values.first else { return 0 }
    var bestIndex = 0
    for (index, value) in values.enumerated() where value > bestValue {
      bestValue = value
      bestIndex = index
    }
    return bestIndex
  }
}
