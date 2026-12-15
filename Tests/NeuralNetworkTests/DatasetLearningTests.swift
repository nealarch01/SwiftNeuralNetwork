import Foundation
import NeuralNetwork
import NeuralNetworkDatasets
import Testing

@Suite("Datasets & Learning Verification")
struct DatasetLearningTests {
  @Test("All bundled JSON fixtures load cleanly")
  func bundledFixturesLoad() {
    let fixtures = DatasetCatalog.bundledFixtures()
    let ids = Set(fixtures.map(\.id))

    #expect(ids.contains("fixture-xor"))
    #expect(ids.contains("fixture-logic-gates"))
    #expect(ids.contains("fixture-two-bit-adder"))

    for fixture in fixtures {
      #expect(!fixture.samples.isEmpty)
      for sample in fixture.samples {
        #expect(sample.inputs.count == fixture.inputCount)
        #expect(sample.targets.count == fixture.outputCount)
      }
    }
  }

  @Test("Synthetic datasets are deterministic for a fixed seed")
  func syntheticDatasetsDeterministic() {
    let first = DatasetCatalog.syntheticDatasets(seed: 123)
    let second = DatasetCatalog.syntheticDatasets(seed: 123)
    #expect(first == second)
    #expect(first.count == 6)
  }

  @Test("Network learns and generalizes on linearly separable blobs")
  func learnsLinearlySeparableBlobs() throws {
    let dataset = DatasetCatalog.linearlySeparableBlobs(sampleCount: 160, seed: 42)
    let split = dataset.split(trainRatio: 0.8, seed: 42)

    var rng = SeededRandomNumberGenerator(seed: 42)
    let baseline = try NeuralNetwork(layerStructure: [3, 4, 1], using: &rng)
    var trained = baseline

    let baselineEval = try NetworkEvaluator.evaluate(
      network: baseline,
      samples: split.test,
      taskKind: dataset.taskKind,
      appendBiasInput: true
    )

    try trained.train(
      trainingInputs: split.trainInputs.map { $0 + [1.0] },
      expectedOutputs: split.trainTargets,
      learningRate: 0.25,
      targetError: 0.05,
      epochs: 200
    )

    let trainedEval = try NetworkEvaluator.evaluate(
      network: trained,
      samples: split.test,
      taskKind: dataset.taskKind,
      appendBiasInput: true
    )

    #expect(trainedEval.mse < baselineEval.mse * 0.2)
    #expect((trainedEval.accuracy ?? 0) >= 0.95)
  }

  @Test("Network solves non-linear XOR fixture with bias input feature")
  func learnsXORFixture() throws {
    let xor = try #require(DatasetCatalog.bundledFixtures().first { $0.id == "fixture-xor" })
    var rng = SeededRandomNumberGenerator(seed: 42)
    var network = try NeuralNetwork(layerStructure: [3, 6, 1], using: &rng)

    try network.train(
      trainingInputs: xor.inputs.map { $0 + [1.0] },
      expectedOutputs: xor.targets,
      learningRate: 0.9,
      targetError: 0.01,
      epochs: 5000
    )

    let metrics = try NetworkEvaluator.evaluate(
      network: network,
      samples: xor.samples,
      taskKind: xor.taskKind,
      appendBiasInput: true
    )
    #expect(metrics.mse < 0.01)
    #expect(metrics.accuracy == 1.0)
  }

  @Test("Network learns non-linear concentric circles and generalizes to held-out test set")
  func learnsConcentricCircles() throws {
    let dataset = DatasetCatalog.concentricCircles(sampleCount: 200, seed: 43)
    let split = dataset.split(trainRatio: 0.8, seed: 43)

    var rng = SeededRandomNumberGenerator(seed: 43)
    var network = try NeuralNetwork(layerStructure: [3, 8, 4, 1], using: &rng)

    try network.train(
      trainingInputs: split.trainInputs.map { $0 + [1.0] },
      expectedOutputs: split.trainTargets,
      learningRate: 0.4,
      targetError: 0.2,
      epochs: 800
    )

    let testEval = try NetworkEvaluator.evaluate(
      network: network,
      samples: split.test,
      taskKind: dataset.taskKind,
      appendBiasInput: true
    )
    #expect((testEval.accuracy ?? 0) >= 0.85)
  }

  @Test("Network learns multi-class 4-cluster classification")
  func learnsFourClassClusters() throws {
    let dataset = DatasetCatalog.fourClassClusters(sampleCount: 200, seed: 45)
    let split = dataset.split(trainRatio: 0.8, seed: 45)

    var rng = SeededRandomNumberGenerator(seed: 45)
    var network = try NeuralNetwork(layerStructure: [3, 6, 4], using: &rng)

    try network.train(
      trainingInputs: split.trainInputs.map { $0 + [1.0] },
      expectedOutputs: split.trainTargets,
      learningRate: 0.3,
      targetError: 0.5,
      epochs: 400
    )

    let testEval = try NetworkEvaluator.evaluate(
      network: network,
      samples: split.test,
      taskKind: dataset.taskKind,
      appendBiasInput: true
    )
    #expect((testEval.accuracy ?? 0) >= 0.90)
    #expect(testEval.confusionMatrix?.count == 4)
  }

  @Test("Network approximates 1D sine wave regression better than untrained baseline")
  func learnsSineWaveRegression() throws {
    let dataset = DatasetCatalog.sineWaveRegression(sampleCount: 120, seed: 46)
    let split = dataset.split(trainRatio: 0.8, seed: 46)

    var rng = SeededRandomNumberGenerator(seed: 46)
    let baseline = try NeuralNetwork(layerStructure: [2, 8, 6, 1], using: &rng)
    var trained = baseline

    let baselineEval = try NetworkEvaluator.evaluate(
      network: baseline,
      samples: split.test,
      taskKind: dataset.taskKind,
      appendBiasInput: true
    )

    try trained.train(
      trainingInputs: split.trainInputs.map { $0 + [1.0] },
      expectedOutputs: split.trainTargets,
      learningRate: 0.35,
      targetError: 0.05,
      epochs: 800
    )

    let trainedEval = try NetworkEvaluator.evaluate(
      network: trained,
      samples: split.test,
      taskKind: dataset.taskKind,
      appendBiasInput: true
    )

    #expect(trainedEval.mse < baselineEval.mse * 0.25)
    #expect(trainedEval.mse < 0.015)
  }
}
