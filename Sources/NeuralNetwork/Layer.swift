import Foundation

/// A single fully-connected layer of weights between two consecutive neuron layers.
///
/// Weights are stored in a flat contiguous buffer in row-major order indexed by
/// `outputIndex * inputCount + inputIndex`, giving stride-1 memory access during
/// forward propagation, backpropagation, and weight updates.
public struct Layer: Codable, Equatable, Sendable {
    public let inputCount: Int
    public let outputCount: Int
    public internal(set) var weights: [Double]

    /// Creates a layer with random weights uniformly sampled from `-0.5...0.5`.
    public init<G: RandomNumberGenerator>(
        inputCount: Int,
        outputCount: Int,
        using generator: inout G
    ) throws {
        guard inputCount >= 1, outputCount >= 1 else {
            throw NeuralNetworkError.invalidLayerStructure(
                reason: "Layer dimensions must be at least 1x1 (got \(inputCount)x\(outputCount))."
            )
        }
        self.inputCount = inputCount
        self.outputCount = outputCount
        let totalWeights = inputCount * outputCount
        self.weights = (0..<totalWeights).map { _ in
            Double.random(in: -0.5...0.5, using: &generator)
        }
    }

    /// Creates a layer with explicit weights in row-major order (`outputIndex * inputCount + inputIndex`).
    public init(inputCount: Int, outputCount: Int, weights: [Double]) throws {
        guard inputCount >= 1, outputCount >= 1 else {
            throw NeuralNetworkError.invalidLayerStructure(
                reason: "Layer dimensions must be at least 1x1 (got \(inputCount)x\(outputCount))."
            )
        }
        let expectedCount = inputCount * outputCount
        guard weights.count == expectedCount else {
            throw NeuralNetworkError.invalidWeightsCount(expected: expectedCount, actual: weights.count)
        }
        self.inputCount = inputCount
        self.outputCount = outputCount
        self.weights = weights
    }

    /// Accesses the weight connecting `inputIndex` in the previous layer to `outputIndex` in this layer.
    public subscript(input inputIndex: Int, output outputIndex: Int) -> Double {
        get {
            weights[outputIndex * inputCount + inputIndex]
        }
        set {
            weights[outputIndex * inputCount + inputIndex] = newValue
        }
    }
}
