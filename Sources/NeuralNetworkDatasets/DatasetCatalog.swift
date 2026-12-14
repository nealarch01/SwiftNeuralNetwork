import Foundation

/// On-disk JSON format for bundled and user-imported datasets.
public struct DatasetFilePayload: Codable, Sendable {
  public struct RawSample: Codable, Sendable {
    public let inputs: [Double]
    public let targets: [Double]
  }

  public let id: String?
  public let name: String
  public let summary: String?
  public let task: String // "binary", "multiclass", "regression"
  public let positiveLabel: String?
  public let negativeLabel: String?
  public let classLabels: [String]?
  public let visualization: String? // "plane2D", "curve1D", "tabular"
  public let featureNames: [String]?
  public let targetNames: [String]?
  public let recommendedHiddenLayers: [Int]?
  public let recommendedLearningRate: Double?
  public let recommendedEpochs: Int?
  public let recommendBiasInput: Bool?
  public let samples: [RawSample]

  public func toDataset(source: DatasetSourceKind, fallbackID: String) -> Dataset {
    let inputCount = samples.first?.inputs.count ?? 0
    let outputCount = samples.first?.targets.count ?? 0

    let resolvedTask: DatasetTaskKind = switch task.lowercased() {
    case "binary":
      .binaryClassification(
        positiveLabel: positiveLabel ?? "Class 1",
        negativeLabel: negativeLabel ?? "Class 0"
      )
    case "multiclass":
      .multiClassClassification(
        labels: classLabels ?? (0..<max(outputCount, 1)).map { "Class \($0)" }
      )
    default:
      .regression
    }

    let resolvedVisualization: DatasetVisualizationKind = {
      if let visualization, let parsed = DatasetVisualizationKind(rawValue: visualization) {
        return parsed
      }
      if inputCount == 2 && outputCount >= 1 {
        return .plane2D
      }
      if inputCount == 1 && outputCount == 1 {
        return .curve1D
      }
      return .tabular
    }()

    let resolvedFeatures = featureNames ?? (0..<inputCount).map { "x\($0)" }
    let resolvedTargets = targetNames ?? (0..<outputCount).map { "y\($0)" }

    let indexedSamples = samples.enumerated().map { index, raw in
      DataSample(id: index, inputs: raw.inputs, targets: raw.targets)
    }

    return Dataset(
      id: id ?? fallbackID,
      name: name,
      summary: summary ?? "Loaded from JSON dataset file.",
      source: source,
      taskKind: resolvedTask,
      visualizationKind: resolvedVisualization,
      featureNames: resolvedFeatures,
      targetNames: resolvedTargets,
      recommendedHiddenLayers: recommendedHiddenLayers ?? [6],
      recommendedLearningRate: recommendedLearningRate ?? 0.5,
      recommendedEpochs: recommendedEpochs ?? 2000,
      recommendBiasInput: recommendBiasInput ?? true,
      samples: indexedSamples
    )
  }
}

/// Built-in catalog of bundled JSON fixtures and deterministic synthetic datasets.
public enum DatasetCatalog {
  /// Loads all built-in datasets (bundled JSON fixtures + synthetic benchmarks).
  public static func allBuiltInDatasets(seed: UInt64 = 42) -> [Dataset] {
    bundledFixtures() + syntheticDatasets(seed: seed)
  }

  /// Loads bundled JSON fixture datasets from module resources.
  public static func bundledFixtures() -> [Dataset] {
    let resourceNames = ["xor", "logic_gates", "two_bit_adder"]
    return resourceNames.compactMap { name in
      guard let url = Bundle.module.url(forResource: name, withExtension: "json") else {
        return nil
      }
      return try? loadDataset(from: url, source: .bundledFixture)
    }
  }

  /// Loads a dataset from an arbitrary JSON file URL on disk.
  public static func loadDataset(from url: URL, source: DatasetSourceKind = .imported) throws -> Dataset {
    let data = try Data(contentsOf: url)
    let payload = try JSONDecoder().decode(DatasetFilePayload.self, from: data)
    return payload.toDataset(source: source, fallbackID: "imported-\(url.lastPathComponent)")
  }

  /// Generates all synthetic benchmark datasets deterministically from `seed`.
  public static func syntheticDatasets(seed: UInt64 = 42) -> [Dataset] {
    [
      linearlySeparableBlobs(sampleCount: 160, seed: seed),
      concentricCircles(sampleCount: 200, seed: seed &+ 1),
      fourQuadrants(sampleCount: 200, seed: seed &+ 2),
      fourClassClusters(sampleCount: 200, seed: seed &+ 3),
      sineWaveRegression(sampleCount: 120, seed: seed &+ 4),
      twoSpirals(sampleCount: 200, seed: seed &+ 5),
    ]
  }

  // MARK: - Synthetic Generators

  /// Tier 1: Two linearly separable 2D Gaussian clusters.
  public static func linearlySeparableBlobs(sampleCount: Int = 160, seed: UInt64 = 42) -> Dataset {
    var rng = SeededRandomNumberGenerator(seed: seed)
    let perClass = max(2, sampleCount / 2)
    var samples: [DataSample] = []
    samples.reserveCapacity(perClass * 2)

    for i in 0..<perClass {
      let x0 = rng.nextGaussian(mean: -0.55, standardDeviation: 0.22)
      let y0 = rng.nextGaussian(mean: -0.45, standardDeviation: 0.22)
      samples.append(DataSample(id: i * 2, inputs: [x0, y0], targets: [0.0]))

      let x1 = rng.nextGaussian(mean: 0.55, standardDeviation: 0.22)
      let y1 = rng.nextGaussian(mean: 0.45, standardDeviation: 0.22)
      samples.append(DataSample(id: i * 2 + 1, inputs: [x1, y1], targets: [1.0]))
    }

    return Dataset(
      id: "synthetic-blobs",
      name: "Linearly Separable Blobs",
      summary: "Tier 1 smoke test: two 2D Gaussian clusters. Verifies the network learns a clean linear boundary and generalizes to unseen points.",
      source: .synthetic,
      taskKind: .binaryClassification(positiveLabel: "Upper-Right (1)", negativeLabel: "Lower-Left (0)"),
      visualizationKind: .plane2D,
      featureNames: ["x1", "x2"],
      targetNames: ["class"],
      recommendedHiddenLayers: [4],
      recommendedLearningRate: 0.25,
      recommendedEpochs: 300,
      recommendBiasInput: true,
      samples: samples
    )
  }

  /// Tier 2: Inner circle vs outer ring — requires a non-linear hidden layer.
  public static func concentricCircles(sampleCount: Int = 200, seed: UInt64 = 43) -> Dataset {
    var rng = SeededRandomNumberGenerator(seed: seed)
    let perClass = max(2, sampleCount / 2)
    var samples: [DataSample] = []
    samples.reserveCapacity(perClass * 2)

    for i in 0..<perClass {
      let angle0 = Double.random(in: 0..<(2.0 * .pi), using: &rng)
      let radius0 = abs(rng.nextGaussian(mean: 0.30, standardDeviation: 0.08))
      samples.append(DataSample(
        id: i * 2,
        inputs: [radius0 * cos(angle0), radius0 * sin(angle0)],
        targets: [1.0]
      ))

      let angle1 = Double.random(in: 0..<(2.0 * .pi), using: &rng)
      let radius1 = max(0.55, rng.nextGaussian(mean: 0.85, standardDeviation: 0.08))
      samples.append(DataSample(
        id: i * 2 + 1,
        inputs: [radius1 * cos(angle1), radius1 * sin(angle1)],
        targets: [0.0]
      ))
    }

    return Dataset(
      id: "synthetic-circles",
      name: "Concentric Circles",
      summary: "Tier 2 non-linear test: points inside a center disk (1) vs an outer ring (0). Proves hidden layers can bend decision boundaries around a closed region.",
      source: .synthetic,
      taskKind: .binaryClassification(positiveLabel: "Inner Disk (1)", negativeLabel: "Outer Ring (0)"),
      visualizationKind: .plane2D,
      featureNames: ["x1", "x2"],
      targetNames: ["inside"],
      recommendedHiddenLayers: [8, 4],
      recommendedLearningRate: 0.4,
      recommendedEpochs: 1200,
      recommendBiasInput: true,
      samples: samples
    )
  }

  /// Tier 2: Continuous noisy XOR across 4 quadrants.
  public static func fourQuadrants(sampleCount: Int = 200, seed: UInt64 = 44) -> Dataset {
    var rng = SeededRandomNumberGenerator(seed: seed)
    let perQuadrant = max(2, sampleCount / 4)
    let centers: [(Double, Double, Double)] = [
      (-0.55, -0.55, 0.0),
      (0.55, 0.55, 0.0),
      (-0.55, 0.55, 1.0),
      (0.55, -0.55, 1.0),
    ]

    var samples: [DataSample] = []
    samples.reserveCapacity(perQuadrant * 4)
    var nextID = 0

    for i in 0..<perQuadrant {
      _ = i
      for (cx, cy, label) in centers {
        let x = rng.nextGaussian(mean: cx, standardDeviation: 0.18)
        let y = rng.nextGaussian(mean: cy, standardDeviation: 0.18)
        samples.append(DataSample(id: nextID, inputs: [x, y], targets: [label]))
        nextID += 1
      }
    }

    return Dataset(
      id: "synthetic-quadrants",
      name: "Four Quadrants (Noisy XOR)",
      summary: "Tier 2 non-linear test: continuous 2D XOR distribution with Gaussian spread. Great for inspecting diagonal decision regions.",
      source: .synthetic,
      taskKind: .binaryClassification(positiveLabel: "Opposite Signs (1)", negativeLabel: "Same Sign (0)"),
      visualizationKind: .plane2D,
      featureNames: ["x1", "x2"],
      targetNames: ["xor"],
      recommendedHiddenLayers: [6, 4],
      recommendedLearningRate: 0.4,
      recommendedEpochs: 1000,
      recommendBiasInput: true,
      samples: samples
    )
  }

  /// Tier 3: 4-class 2D clusters with one-hot targets.
  public static func fourClassClusters(sampleCount: Int = 200, seed: UInt64 = 45) -> Dataset {
    var rng = SeededRandomNumberGenerator(seed: seed)
    let perClass = max(2, sampleCount / 4)
    let centers: [(Double, Double, [Double])] = [
      (-0.6, 0.6, [1, 0, 0, 0]),
      (0.6, 0.6, [0, 1, 0, 0]),
      (-0.6, -0.6, [0, 0, 1, 0]),
      (0.6, -0.6, [0, 0, 0, 1]),
    ]

    var samples: [DataSample] = []
    samples.reserveCapacity(perClass * 4)
    var nextID = 0

    for _ in 0..<perClass {
      for (cx, cy, target) in centers {
        let x = rng.nextGaussian(mean: cx, standardDeviation: 0.19)
        let y = rng.nextGaussian(mean: cy, standardDeviation: 0.19)
        samples.append(DataSample(id: nextID, inputs: [x, y], targets: target))
        nextID += 1
      }
    }

    return Dataset(
      id: "synthetic-four-clusters",
      name: "Four-Class Clusters",
      summary: "Tier 3 multi-class test: four 2D Gaussian clusters with one-hot targets. Tests multi-output argmax classification and confusion matrix tracking.",
      source: .synthetic,
      taskKind: .multiClassClassification(labels: ["North-West", "North-East", "South-West", "South-East"]),
      visualizationKind: .plane2D,
      featureNames: ["x1", "x2"],
      targetNames: ["NW", "NE", "SW", "SE"],
      recommendedHiddenLayers: [6],
      recommendedLearningRate: 0.3,
      recommendedEpochs: 500,
      recommendBiasInput: true,
      samples: samples
    )
  }

  /// Tier 3: 1D smooth function approximation scaled inside sigmoid range [0.1, 0.9].
  public static func sineWaveRegression(sampleCount: Int = 120, seed: UInt64 = 46) -> Dataset {
    var rng = SeededRandomNumberGenerator(seed: seed)
    var samples: [DataSample] = []
    samples.reserveCapacity(sampleCount)

    for i in 0..<sampleCount {
      let x = -1.0 + 2.0 * (Double(i) / Double(max(1, sampleCount - 1)))
      let cleanY = 0.5 + 0.38 * sin(x * .pi)
      let noisyY = min(0.95, max(0.05, cleanY + rng.nextGaussian(mean: 0.0, standardDeviation: 0.025)))
      samples.append(DataSample(id: i, inputs: [x], targets: [noisyY]))
    }

    return Dataset(
      id: "synthetic-sine",
      name: "Sine Wave Regression",
      summary: "Tier 3 continuous regression: approximates y = 0.5 + 0.38 * sin(pi * x) on [-1, 1] with mild noise, scaled to stay within sigmoid's active range.",
      source: .synthetic,
      taskKind: .regression,
      visualizationKind: .curve1D,
      featureNames: ["x"],
      targetNames: ["y"],
      recommendedHiddenLayers: [8, 6],
      recommendedLearningRate: 0.35,
      recommendedEpochs: 1500,
      recommendBiasInput: true,
      samples: samples
    )
  }

  /// Stress test: Two interleaved spirals (challenging for vanilla sigmoid SGD without momentum/ReLU).
  public static func twoSpirals(sampleCount: Int = 200, seed: UInt64 = 47) -> Dataset {
    var rng = SeededRandomNumberGenerator(seed: seed)
    let perArm = max(2, sampleCount / 2)
    var samples: [DataSample] = []
    samples.reserveCapacity(perArm * 2)

    for i in 0..<perArm {
      let t = Double(i) / Double(perArm)
      let r = 0.15 + 0.85 * t
      let theta = 2.6 * .pi * t

      let x0 = r * cos(theta) + rng.nextGaussian(mean: 0, standardDeviation: 0.03)
      let y0 = r * sin(theta) + rng.nextGaussian(mean: 0, standardDeviation: 0.03)
      samples.append(DataSample(id: i * 2, inputs: [x0, y0], targets: [0.0]))

      let x1 = r * cos(theta + .pi) + rng.nextGaussian(mean: 0, standardDeviation: 0.03)
      let y1 = r * sin(theta + .pi) + rng.nextGaussian(mean: 0, standardDeviation: 0.03)
      samples.append(DataSample(id: i * 2 + 1, inputs: [x1, y1], targets: [1.0]))
    }

    return Dataset(
      id: "synthetic-spirals",
      name: "Two Spirals (Stress Test)",
      summary: "Hard benchmark: two intertwined spiral arms. Intentionally challenging for vanilla sigmoid SGD—great for tracking future improvements (biases, ReLU, Adam).",
      source: .synthetic,
      taskKind: .binaryClassification(positiveLabel: "Arm B (1)", negativeLabel: "Arm A (0)"),
      visualizationKind: .plane2D,
      featureNames: ["x1", "x2"],
      targetNames: ["arm"],
      recommendedHiddenLayers: [12, 12],
      recommendedLearningRate: 0.5,
      recommendedEpochs: 4000,
      recommendBiasInput: true,
      samples: samples
    )
  }
}
