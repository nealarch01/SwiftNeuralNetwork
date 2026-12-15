import Foundation
import Testing
@testable import NeuralNetwork

/// Deterministic splitmix64 PRNG for reproducible tests.
struct SeededGenerator: RandomNumberGenerator {
    private var state: UInt64

    init(seed: UInt64) {
        self.state = seed
    }

    mutating func next() -> UInt64 {
        state &+= 0x9e3779b97f4a7c15
        var z = state
        z = (z ^ (z >> 30)) &* 0xbf58476d1ce4e5b9
        z = (z ^ (z >> 27)) &* 0x94d049bb133111eb
        return z ^ (z >> 31)
    }
}

@Suite("NeuralNetwork")
struct NeuralNetworkTests {
    // MARK: - Initialization & Validation

    @Test("Initializes valid layer structure with expected dimensions")
    func validInitialization() throws {
        var rng = SeededGenerator(seed: 42)
        let network = try NeuralNetwork(layerStructure: [4, 3, 2, 1], using: &rng)

        #expect(network.layerStructure == [4, 3, 2, 1])
        #expect(network.inputCount == 4)
        #expect(network.outputCount == 1)
        #expect(network.layers.count == 3)
        #expect(network.layers[0].inputCount == 4)
        #expect(network.layers[0].outputCount == 3)
        #expect(network.layers[0].weights.count == 12)
        #expect(network.layers[1].weights.count == 6)
        #expect(network.layers[2].weights.count == 2)
    }

    @Test("Rejects invalid layer structures", arguments: [
        [],
        [3],
        [4, 0, 1],
        [4, -2, 1],
        [0, 2]
    ])
    func invalidLayerStructure(_ structure: [Int]) {
        #expect(throws: NeuralNetworkError.self) {
            _ = try NeuralNetwork(layerStructure: structure)
        }
    }

    @Test("Deterministic initialization with the same seed produces identical networks")
    func deterministicInitialization() throws {
        var rng1 = SeededGenerator(seed: 12345)
        var rng2 = SeededGenerator(seed: 12345)

        let net1 = try NeuralNetwork(layerStructure: [3, 4, 2], using: &rng1)
        let net2 = try NeuralNetwork(layerStructure: [3, 4, 2], using: &rng2)

        #expect(net1 == net2)
    }

    // MARK: - Value Semantics & Concurrency

    @Test("Copying a network produces an independent value")
    func valueSemanticsOnCopyAndTrain() throws {
        var rng = SeededGenerator(seed: 7)
        let original = try NeuralNetwork(layerStructure: [2, 3, 1], using: &rng)
        var copy = original

        try copy.train(
            trainingInputs: [[1.0, 0.0], [0.0, 1.0]],
            expectedOutputs: [[1.0], [0.0]],
            learningRate: 0.5,
            targetError: 0.001,
            epochs: 20
        )

        #expect(copy != original)
        #expect(copy.layers != original.layers)
        #expect(try original.predict([1.0, 0.0]) != copy.predict([1.0, 0.0]))
    }

    @Test("Concurrent predictions on a shared Sendable network return identical results")
    func concurrentPredict() async throws {
        var rng = SeededGenerator(seed: 99)
        let network = try NeuralNetwork(layerStructure: [3, 5, 2], using: &rng)
        let input = [0.25, -0.5, 0.75]
        let expected = try network.predict(input)

        let results = try await withThrowingTaskGroup(of: [Double].self) { group in
            for _ in 0..<16 {
                group.addTask {
                    try network.predict(input)
                }
            }
            var collected: [[Double]] = []
            for try await output in group {
                collected.append(output)
            }
            return collected
        }

        #expect(results.count == 16)
        for output in results {
            #expect(output == expected)
        }
    }

    // MARK: - Forward Pass & Validation

    @Test("Forward pass matches exact sigmoid computation for known weights")
    func exactForwardPass() throws {
        // 2 -> 2 -> 1 network
        let layer0 = try Layer(
            inputCount: 2,
            outputCount: 2,
            weights: [
                0.5, -0.25, // output 0: 0.5 * x0 + (-0.25) * x1
                -0.1, 0.4   // output 1: -0.1 * x0 + 0.4 * x1
            ]
        )
        let layer1 = try Layer(
            inputCount: 2,
            outputCount: 1,
            weights: [0.3, -0.6]
        )
        let network = try NeuralNetwork(layerStructure: [2, 2, 1], layers: [layer0, layer1])

        let sigmoid: (Double) -> Double = { 1.0 / (1.0 + exp(-$0)) }
        let x0 = 1.0
        let x1 = 2.0
        let h0 = sigmoid(0.5 * x0 - 0.25 * x1)
        let h1 = sigmoid(-0.1 * x0 + 0.4 * x1)
        let expectedOutput = sigmoid(0.3 * h0 - 0.6 * h1)

        let actual = try network.predict([x0, x1])
        #expect(actual.count == 1)
        #expect(abs(actual[0] - expectedOutput) < 1e-12)
    }

    @Test("Predict throws on input dimension mismatch")
    func predictInputMismatch() throws {
        let network = try NeuralNetwork(layerStructure: [3, 2, 1])

        #expect(throws: NeuralNetworkError.inputDimensionMismatch(expected: 3, actual: 2)) {
            _ = try network.predict([1.0, 2.0])
        }
        #expect(throws: NeuralNetworkError.inputDimensionMismatch(expected: 3, actual: 4)) {
            _ = try network.predict([1.0, 2.0, 3.0, 4.0])
        }
    }

    // MARK: - Training & Backpropagation

    @Test("Train validates dataset sizes, dimensions, and hyperparameters")
    func trainValidationErrors() throws {
        var network = try NeuralNetwork(layerStructure: [2, 2, 1])

        #expect(throws: NeuralNetworkError.datasetSizeMismatch(inputs: 2, expectedOutputs: 1)) {
            try network.train(
                trainingInputs: [[1, 0], [0, 1]],
                expectedOutputs: [[1]],
                learningRate: 0.5,
                targetError: 0.01,
                epochs: 10
            )
        }

        #expect(throws: NeuralNetworkError.inputDimensionMismatch(expected: 2, actual: 3)) {
            try network.train(
                trainingInputs: [[1, 0, 1]],
                expectedOutputs: [[1]],
                learningRate: 0.5,
                targetError: 0.01,
                epochs: 10
            )
        }

        #expect(throws: NeuralNetworkError.outputDimensionMismatch(expected: 1, actual: 2)) {
            try network.train(
                trainingInputs: [[1, 0]],
                expectedOutputs: [[1, 0]],
                learningRate: 0.5,
                targetError: 0.01,
                epochs: 10
            )
        }

        #expect(throws: NeuralNetworkError.self) {
            try network.train(
                trainingInputs: [[1, 0]],
                expectedOutputs: [[1]],
                learningRate: 0.0,
                targetError: 0.01,
                epochs: 10
            )
        }
    }

    @Test("Single backpropagation step matches numerical finite-difference gradient")
    func numericalGradientCheck() throws {
        var rng = SeededGenerator(seed: 2026)
        let initial = try NeuralNetwork(layerStructure: [3, 4, 2], using: &rng)
        let input = [0.6, -0.3, 0.9]
        let expected = [0.8, 0.2]
        let learningRate = 1e-4
        let epsilon = 1e-6

        // Run one SGD step to inspect the analytical weight updates:
        // Δw = -learningRate * d(0.5 * sum((y - t)^2))/dw
        var updated = initial
        try updated.train(
            trainingInputs: [input],
            expectedOutputs: [expected],
            learningRate: learningRate,
            targetError: 0.0,
            epochs: 1
        )

        func halfSquaredError(for net: NeuralNetwork) throws -> Double {
            let output = try net.predict(input)
            return zip(output, expected).reduce(0.0) { acc, pair in
                let diff = pair.0 - pair.1
                return acc + 0.5 * diff * diff
            }
        }

        for layerIndex in 0..<initial.layers.count {
            let layer = initial.layers[layerIndex]
            for weightIndex in 0..<layer.weights.count {
                var plusLayers = initial.layers
                plusLayers[layerIndex].weights[weightIndex] += epsilon
                let plusNet = try NeuralNetwork(layerStructure: initial.layerStructure, layers: plusLayers)

                var minusLayers = initial.layers
                minusLayers[layerIndex].weights[weightIndex] -= epsilon
                let minusNet = try NeuralNetwork(layerStructure: initial.layerStructure, layers: minusLayers)

                let numericalGradient = try (halfSquaredError(for: plusNet) - halfSquaredError(for: minusNet)) / (2.0 * epsilon)
                let analyticalGradient = (initial.layers[layerIndex].weights[weightIndex] - updated.layers[layerIndex].weights[weightIndex]) / learningRate

                #expect(abs(numericalGradient - analyticalGradient) < 1e-6)
            }
        }
    }

    @Test("Training converges and invokes epoch callback")
    func trainingConverges() throws {
        var rng = SeededGenerator(seed: 101)
        var network = try NeuralNetwork(layerStructure: [2, 3, 1], using: &rng)

        let inputs = [
            [1.0, 0.0],
            [0.0, 1.0]
        ]
        let expected = [
            [1.0],
            [0.0]
        ]

        var recordedMetrics: [EpochMetrics] = []
        let result = try network.train(
            trainingInputs: inputs,
            expectedOutputs: expected,
            learningRate: 0.65,
            targetError: 0.01,
            epochs: 500
        ) { metrics in
            recordedMetrics.append(metrics)
        }

        #expect(result.reachedTargetError)
        #expect(result.finalError <= 0.01)
        #expect(result.epochsRun == recordedMetrics.count)
        #expect(recordedMetrics.last?.error == result.finalError)

        let out1 = try network.predict([1.0, 0.0])[0]
        let out2 = try network.predict([0.0, 1.0])[0]
        #expect(out1 > 0.9)
        #expect(out2 < 0.1)
    }

    // MARK: - Serialization

    @Test("Codable round-trip preserves network weights and predictions")
    func codableRoundTrip() throws {
        var rng = SeededGenerator(seed: 555)
        var network = try NeuralNetwork(layerStructure: [4, 3, 2], using: &rng)
        try network.train(
            trainingInputs: [[1, 0, 1, 0], [0, 1, 0, 1]],
            expectedOutputs: [[1, 0], [0, 1]],
            learningRate: 0.5,
            targetError: 0.05,
            epochs: 10
        )

        let data = try JSONEncoder().encode(network)
        let decoded = try JSONDecoder().decode(NeuralNetwork.self, from: data)

        #expect(decoded == network)
        #expect(try decoded.predict([1, 0, 1, 0]) == network.predict([1, 0, 1, 0]))
    }
}
