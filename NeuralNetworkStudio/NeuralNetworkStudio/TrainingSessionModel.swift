import Foundation
import NeuralNetwork
import NeuralNetworkDatasets
import Observation

/// A single point on the training loss / accuracy curve.
struct LossPoint: Identifiable, Equatable, Sendable {
  let epoch: Int
  let trainMSE: Double
  let testMSE: Double
  let trainAccuracy: Double?
  let testAccuracy: Double?

  var id: Int { epoch }
}

enum TrainingStatus: Equatable, Sendable {
  case idle
  case training
  case targetReached
  case completed
  case stopped
  case error(String)

  var label: String {
    switch self {
    case .idle: "Ready"
    case .training: "Training..."
    case .targetReached: "Target Reached"
    case .completed: "Completed"
    case .stopped: "Stopped"
    case .error: "Error"
    }
  }

  var isRunning: Bool {
    self == .training
  }
}

@MainActor
@Observable
final class TrainingSessionModel {
  // MARK: - Curated Starter Datasets
  let datasets: [Dataset]
  var selectedDatasetID: String

  // MARK: - User-Adjustable Parameters (2 core levers)
  var hiddenNeuronCount: Int = 4
  var learningRate: Double = 0.25

  // MARK: - Smart Defaults (Derived Per Dataset)
  private(set) var maxEpochs: Int = 500
  private(set) var targetError: Double = 0.01
  private(set) var trainRatio: Double = 0.8
  private let seed: UInt64 = 42
  private(set) var appendBiasInput: Bool = true

  // MARK: - Live Model & Metrics State
  private(set) var split: DatasetSplit
  private(set) var network: NeuralNetwork
  private(set) var baselineNetwork: NeuralNetwork
  private(set) var currentEpoch: Int = 0
  private(set) var status: TrainingStatus = .idle
  private(set) var lossHistory: [LossPoint] = []
  private(set) var trainMetrics: EvaluationMetrics?
  private(set) var testMetrics: EvaluationMetrics?
  private(set) var baselineTestMetrics: EvaluationMetrics?

  private var trainingTask: Task<Void, Never>?

  private static let starterDatasetOrder: [String] = [
    "synthetic-blobs",
    "fixture-xor",
    "synthetic-circles",
    "synthetic-sine",
    "synthetic-four-clusters",
  ]

  var selectedDataset: Dataset {
    datasets.first(where: { $0.id == selectedDatasetID }) ?? datasets[0]
  }

  var effectiveInputCount: Int {
    selectedDataset.inputCount + (appendBiasInput ? 1 : 0)
  }

  var layerStructure: [Int] {
    [effectiveInputCount, hiddenNeuronCount, selectedDataset.outputCount]
  }

  init() {
    let all = DatasetCatalog.allBuiltInDatasets(seed: 42)
    let curated = Self.starterDatasetOrder.compactMap { id in
      all.first(where: { $0.id == id })
    }
    let resolvedDatasets = curated.isEmpty ? all : curated
    self.datasets = resolvedDatasets

    let defaultDataset = resolvedDatasets[0]
    let defaultHidden = defaultDataset.recommendedHiddenLayers.first ?? 4
    let defaultTrainRatio = defaultDataset.samples.count <= 16 ? 1.0 : 0.8

    self.selectedDatasetID = defaultDataset.id
    self.hiddenNeuronCount = defaultHidden
    self.learningRate = defaultDataset.recommendedLearningRate
    self.maxEpochs = defaultDataset.recommendedEpochs
    self.appendBiasInput = defaultDataset.recommendBiasInput
    self.trainRatio = defaultTrainRatio

    let initialSplit = defaultDataset.split(trainRatio: defaultTrainRatio, seed: 42)
    self.split = initialSplit

    var rng = SeededRandomNumberGenerator(seed: 42)
    let structure = [
      defaultDataset.inputCount + (defaultDataset.recommendBiasInput ? 1 : 0),
      defaultHidden,
      defaultDataset.outputCount,
    ]
    let initialNet = (try? NeuralNetwork(layerStructure: structure, using: &rng))
      ?? (try! NeuralNetwork(layerStructure: [2, 4, 1]))
    self.network = initialNet
    self.baselineNetwork = initialNet

    refreshEvaluation(recordHistoryPoint: true)
    self.baselineTestMetrics = self.testMetrics
  }

  // MARK: - Dataset & Parameter Updates

  func selectDataset(id: String) {
    guard id != selectedDatasetID, let dataset = datasets.first(where: { $0.id == id }) else {
      return
    }
    stopTraining()
    selectedDatasetID = dataset.id
    hiddenNeuronCount = dataset.recommendedHiddenLayers.first ?? 4
    learningRate = dataset.recommendedLearningRate
    maxEpochs = dataset.recommendedEpochs
    appendBiasInput = dataset.recommendBiasInput
    trainRatio = dataset.samples.count <= 16 ? 1.0 : 0.8
    resetNetwork()
  }

  func updateHiddenNeuronCount(_ count: Int) {
    let clamped = min(max(count, 1), 16)
    guard clamped != hiddenNeuronCount else { return }
    hiddenNeuronCount = clamped
    resetNetwork()
  }

  // MARK: - Reset & Evaluation

  func resetNetwork() {
    stopTraining()
    let dataset = selectedDataset
    split = dataset.split(trainRatio: trainRatio, seed: seed)

    do {
      var rng = SeededRandomNumberGenerator(seed: seed)
      let fresh = try NeuralNetwork(layerStructure: layerStructure, using: &rng)
      network = fresh
      baselineNetwork = fresh
      currentEpoch = 0
      lossHistory = []
      status = .idle
      refreshEvaluation(recordHistoryPoint: true)
      baselineTestMetrics = testMetrics
    } catch {
      status = .error(error.localizedDescription)
    }
  }

  // MARK: - Training Control

  func startTraining() {
    guard !status.isRunning else { return }

    if currentEpoch >= maxEpochs || status == .targetReached || status == .completed {
      resetNetwork()
    }

    status = .training

    let remainingEpochs = max(1, maxEpochs - currentEpoch)
    let startEpoch = currentEpoch
    let learningRate = self.learningRate
    let targetError = self.targetError
    let appendBias = self.appendBiasInput
    let currentSplit = self.split
    let taskKind = selectedDataset.taskKind
    var workingNetwork = self.network

    let trainInputs = appendBias
      ? currentSplit.trainInputs.map { $0 + [1.0] }
      : currentSplit.trainInputs
    let trainTargets = currentSplit.trainTargets

    let chunkSize = max(1, min(25, remainingEpochs / 80))

    trainingTask = Task.detached(priority: .userInitiated) { [weak self] in
      var epochsCompleted = 0
      var reachedTarget = false

      while epochsCompleted < remainingEpochs {
        if Task.isCancelled {
          await MainActor.run {
            self?.finishTraining(
              finalNetwork: workingNetwork,
              finalEpoch: startEpoch + epochsCompleted,
              finalStatus: .stopped
            )
          }
          return
        }

        let step = min(chunkSize, remainingEpochs - epochsCompleted)
        do {
          let result = try workingNetwork.train(
            trainingInputs: trainInputs,
            expectedOutputs: trainTargets,
            learningRate: learningRate,
            targetError: targetError,
            epochs: step
          )
          epochsCompleted += result.epochsRun
          reachedTarget = result.reachedTargetError

          let trainEval = try NetworkEvaluator.evaluate(
            network: workingNetwork,
            samples: currentSplit.train,
            taskKind: taskKind,
            appendBiasInput: appendBias
          )
          let testEval = try NetworkEvaluator.evaluate(
            network: workingNetwork,
            samples: currentSplit.test,
            taskKind: taskKind,
            appendBiasInput: appendBias
          )

          let snapshot = workingNetwork
          let epochNow = startEpoch + epochsCompleted

          await MainActor.run {
            self?.applyChunkUpdate(
              network: snapshot,
              epoch: epochNow,
              trainMetrics: trainEval,
              testMetrics: testEval
            )
          }

          if reachedTarget {
            break
          }
        } catch {
          let message = error.localizedDescription
          await MainActor.run {
            self?.status = .error(message)
            self?.trainingTask = nil
          }
          return
        }
      }

      let finalStatus: TrainingStatus = reachedTarget ? .targetReached : .completed
      let finalSnapshot = workingNetwork
      let finalEpoch = startEpoch + epochsCompleted
      await MainActor.run {
        self?.finishTraining(
          finalNetwork: finalSnapshot,
          finalEpoch: finalEpoch,
          finalStatus: finalStatus
        )
      }
    }
  }

  func stopTraining() {
    trainingTask?.cancel()
    trainingTask = nil
    if status == .training {
      status = .stopped
    }
  }

  func stepEpochs(_ count: Int = 25) {
    guard !status.isRunning else { return }
    let appendBias = self.appendBiasInput
    let trainInputs = appendBias
      ? split.trainInputs.map { $0 + [1.0] }
      : split.trainInputs

    do {
      let result = try network.train(
        trainingInputs: trainInputs,
        expectedOutputs: split.trainTargets,
        learningRate: learningRate,
        targetError: targetError,
        epochs: count
      )
      currentEpoch += result.epochsRun
      status = result.reachedTargetError ? .targetReached : .idle
      refreshEvaluation(recordHistoryPoint: true)
    } catch {
      status = .error(error.localizedDescription)
    }
  }

  // MARK: - Private Helpers

  private func applyChunkUpdate(
    network: NeuralNetwork,
    epoch: Int,
    trainMetrics: EvaluationMetrics,
    testMetrics: EvaluationMetrics
  ) {
    self.network = network
    self.currentEpoch = epoch
    self.trainMetrics = trainMetrics
    self.testMetrics = testMetrics
    self.lossHistory.append(
      LossPoint(
        epoch: epoch,
        trainMSE: trainMetrics.mse,
        testMSE: testMetrics.mse,
        trainAccuracy: trainMetrics.accuracy,
        testAccuracy: testMetrics.accuracy
      )
    )
  }

  private func finishTraining(
    finalNetwork: NeuralNetwork,
    finalEpoch: Int,
    finalStatus: TrainingStatus
  ) {
    self.network = finalNetwork
    self.currentEpoch = finalEpoch
    self.status = finalStatus
    self.trainingTask = nil
    refreshEvaluation(recordHistoryPoint: false)
  }

  private func refreshEvaluation(recordHistoryPoint: Bool) {
    let taskKind = selectedDataset.taskKind
    do {
      let trainEval = try NetworkEvaluator.evaluate(
        network: network,
        samples: split.train,
        taskKind: taskKind,
        appendBiasInput: appendBiasInput
      )
      let testEval = try NetworkEvaluator.evaluate(
        network: network,
        samples: split.test,
        taskKind: taskKind,
        appendBiasInput: appendBiasInput
      )
      trainMetrics = trainEval
      testMetrics = testEval

      if recordHistoryPoint {
        lossHistory.append(
          LossPoint(
            epoch: currentEpoch,
            trainMSE: trainEval.mse,
            testMSE: testEval.mse,
            trainAccuracy: trainEval.accuracy,
            testAccuracy: testEval.accuracy
          )
        )
      }
    } catch {
      status = .error(error.localizedDescription)
    }
  }
}
