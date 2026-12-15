import Foundation

/// A feed-forward artificial neural network using sigmoid activations and backpropagation.
///
/// `NeuralNetwork` is a pure value type (`struct` all the way down): copying a network
/// produces an independent copy, and running ``predict(_:)`` does not mutate the network.
public struct NeuralNetwork: Codable, Equatable, Sendable {
    /// Number of neurons in each layer, from input layer to output layer.
    public let layerStructure: [Int]

    /// Weight layers connecting consecutive neuron layers.
    public private(set) var layers: [Layer]

    /// Number of expected input features.
    public var inputCount: Int { layerStructure[0] }

    /// Number of output values produced by the network.
    public var outputCount: Int { layerStructure[layerStructure.count - 1] }

    /// Creates a network with randomly initialized weights using the system random number generator.
    public init(layerStructure: [Int]) throws {
        var generator = SystemRandomNumberGenerator()
        try self.init(layerStructure: layerStructure, using: &generator)
    }

    /// Creates a network with randomly initialized weights using the provided random number generator.
    public init<G: RandomNumberGenerator>(
        layerStructure: [Int],
        using generator: inout G
    ) throws {
        try Self.validateLayerStructure(layerStructure)
        self.layerStructure = layerStructure
        self.layers = try (0..<(layerStructure.count - 1)).map { index in
            try Layer(
                inputCount: layerStructure[index],
                outputCount: layerStructure[index + 1],
                using: &generator
            )
        }
    }

    /// Creates a network with explicit layers matching `layerStructure`.
    public init(layerStructure: [Int], layers: [Layer]) throws {
        try Self.validateLayerStructure(layerStructure)
        let expectedLayerCount = layerStructure.count - 1
        guard layers.count == expectedLayerCount else {
            throw NeuralNetworkError.invalidLayerStructure(
                reason: "Expected \(expectedLayerCount) weight layers for structure \(layerStructure), got \(layers.count)."
            )
        }
        for (index, layer) in layers.enumerated() {
            let expectedIn = layerStructure[index]
            let expectedOut = layerStructure[index + 1]
            guard layer.inputCount == expectedIn && layer.outputCount == expectedOut else {
                throw NeuralNetworkError.layerDimensionMismatch(
                    layerIndex: index,
                    expectedInputs: expectedIn,
                    expectedOutputs: expectedOut,
                    actualInputs: layer.inputCount,
                    actualOutputs: layer.outputCount
                )
            }
        }
        self.layerStructure = layerStructure
        self.layers = layers
    }

    /// Runs a forward pass on `inputs` without mutating the network.
    public func predict(_ inputs: [Double]) throws -> [Double] {
        guard inputs.count == inputCount else {
            throw NeuralNetworkError.inputDimensionMismatch(expected: inputCount, actual: inputs.count)
        }

        var current = inputs
        for layer in layers {
            var next = Array(repeating: 0.0, count: layer.outputCount)
            Self.forwardLayer(layer, inputs: current, outputs: &next)
            current = next
        }
        return current
    }

    /// Trains the network in-place using stochastic gradient descent with backpropagation.
    @discardableResult
    public mutating func train(
        trainingInputs: [[Double]],
        expectedOutputs: [[Double]],
        learningRate: Double,
        targetError: Double,
        epochs: Int,
        onEpoch: ((EpochMetrics) -> Void)? = nil
    ) throws -> TrainingResult {
        guard trainingInputs.count == expectedOutputs.count else {
            throw NeuralNetworkError.datasetSizeMismatch(
                inputs: trainingInputs.count,
                expectedOutputs: expectedOutputs.count
            )
        }
        guard learningRate > 0 && learningRate.isFinite else {
            throw NeuralNetworkError.invalidHyperparameter(
                name: "learningRate",
                reason: "Must be a finite value greater than 0."
            )
        }
        guard targetError >= 0 && targetError.isFinite else {
            throw NeuralNetworkError.invalidHyperparameter(
                name: "targetError",
                reason: "Must be a finite value greater than or equal to 0."
            )
        }
        guard epochs >= 0 else {
            throw NeuralNetworkError.invalidHyperparameter(
                name: "epochs",
                reason: "Must be greater than or equal to 0."
            )
        }

        for row in trainingInputs {
            guard row.count == inputCount else {
                throw NeuralNetworkError.inputDimensionMismatch(expected: inputCount, actual: row.count)
            }
        }
        for expected in expectedOutputs {
            guard expected.count == outputCount else {
                throw NeuralNetworkError.outputDimensionMismatch(expected: outputCount, actual: expected.count)
            }
        }

        var workspace = TrainingWorkspace(layerStructure: layerStructure)
        var lastError = 0.0
        var epochsRun = 0

        for epoch in 0..<epochs {
            var sumError = 0.0
            for sampleIndex in 0..<trainingInputs.count {
                propagateForward(input: trainingInputs[sampleIndex], workspace: &workspace)

                let outputs = workspace.activations[layers.count]
                let expected = expectedOutputs[sampleIndex]
                for outputIndex in 0..<outputCount {
                    let error = expected[outputIndex] - outputs[outputIndex]
                    sumError += error * error
                }

                propagateBackward(expected: expected, workspace: &workspace)
                adjustWeights(learningRate: learningRate, workspace: workspace)
            }

            epochsRun = epoch + 1
            lastError = sumError
            onEpoch?(EpochMetrics(epoch: epoch, error: sumError))

            if sumError <= targetError {
                return TrainingResult(
                    epochsRun: epochsRun,
                    finalError: lastError,
                    reachedTargetError: true
                )
            }
        }

        return TrainingResult(
            epochsRun: epochsRun,
            finalError: lastError,
            reachedTargetError: epochsRun > 0 && lastError <= targetError
        )
    }
}

// MARK: - Private Implementation
private extension NeuralNetwork {
    static func validateLayerStructure(_ layerStructure: [Int]) throws {
        guard layerStructure.count >= 2 else {
            throw NeuralNetworkError.invalidLayerStructure(
                reason: "Network must have at least 2 layers (got \(layerStructure.count))."
            )
        }
        for (index, count) in layerStructure.enumerated() where count < 1 {
            throw NeuralNetworkError.invalidLayerStructure(
                reason: "Layer \(index) must have at least 1 neuron (got \(count))."
            )
        }
    }

    static func sigmoid(_ x: Double) -> Double {
        1.0 / (1.0 + exp(-x))
    }

    static func sigmoidDerivative(fromOutput y: Double) -> Double {
        y * (1.0 - y)
    }

    static func forwardLayer(_ layer: Layer, inputs: [Double], outputs: inout [Double]) {
        let inputCount = layer.inputCount
        let outputCount = layer.outputCount
        for outputIndex in 0..<outputCount {
            let rowOffset = outputIndex * inputCount
            var weightedSum = 0.0
            for inputIndex in 0..<inputCount {
                weightedSum += layer.weights[rowOffset + inputIndex] * inputs[inputIndex]
            }
            outputs[outputIndex] = sigmoid(weightedSum)
        }
    }

    func propagateForward(input: [Double], workspace: inout TrainingWorkspace) {
        workspace.activations[0] = input
        for layerIndex in 0..<layers.count {
            let layer = layers[layerIndex]
            let inputCount = layer.inputCount
            let outputCount = layer.outputCount
            for outputIndex in 0..<outputCount {
                let rowOffset = outputIndex * inputCount
                var weightedSum = 0.0
                for inputIndex in 0..<inputCount {
                    weightedSum += layer.weights[rowOffset + inputIndex] * workspace.activations[layerIndex][inputIndex]
                }
                workspace.activations[layerIndex + 1][outputIndex] = Self.sigmoid(weightedSum)
            }
        }
    }

    func propagateBackward(expected: [Double], workspace: inout TrainingWorkspace) {
        let lastLayerIndex = layers.count - 1

        // Output layer deltas
        let lastLayer = layers[lastLayerIndex]
        for outputIndex in 0..<lastLayer.outputCount {
            let activation = workspace.activations[lastLayerIndex + 1][outputIndex]
            let error = activation - expected[outputIndex]
            workspace.deltas[lastLayerIndex][outputIndex] = error * Self.sigmoidDerivative(fromOutput: activation)
        }

        // Hidden layer deltas (skipping the input layer since it has no incoming weights)
        if lastLayerIndex > 0 {
            for layerIndex in stride(from: lastLayerIndex - 1, through: 0, by: -1) {
                let nextLayer = layers[layerIndex + 1]
                let hiddenCount = nextLayer.inputCount
                let nextOutputCount = nextLayer.outputCount

                for hiddenIndex in 0..<hiddenCount {
                    workspace.errors[layerIndex][hiddenIndex] = 0.0
                }

                for nextOutputIndex in 0..<nextOutputCount {
                    let rowOffset = nextOutputIndex * hiddenCount
                    let nextDelta = workspace.deltas[layerIndex + 1][nextOutputIndex]
                    for hiddenIndex in 0..<hiddenCount {
                        workspace.errors[layerIndex][hiddenIndex] += nextLayer.weights[rowOffset + hiddenIndex] * nextDelta
                    }
                }

                for hiddenIndex in 0..<hiddenCount {
                    let activation = workspace.activations[layerIndex + 1][hiddenIndex]
                    workspace.deltas[layerIndex][hiddenIndex] =
                        workspace.errors[layerIndex][hiddenIndex] * Self.sigmoidDerivative(fromOutput: activation)
                }
            }
        }
    }

    mutating func adjustWeights(learningRate: Double, workspace: TrainingWorkspace) {
        for layerIndex in 0..<layers.count {
            let inputCount = layers[layerIndex].inputCount
            let outputCount = layers[layerIndex].outputCount
            for outputIndex in 0..<outputCount {
                let rowOffset = outputIndex * inputCount
                let scaledDelta = learningRate * workspace.deltas[layerIndex][outputIndex]
                for inputIndex in 0..<inputCount {
                    layers[layerIndex].weights[rowOffset + inputIndex] -=
                        scaledDelta * workspace.activations[layerIndex][inputIndex]
                }
            }
        }
    }
}
