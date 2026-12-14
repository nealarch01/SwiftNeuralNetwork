import Foundation

/// Errors thrown by ``NeuralNetwork`` initialization, inference, and training.
public enum NeuralNetworkError: Error, Equatable, Sendable {
    case invalidLayerStructure(reason: String)
    case invalidWeightsCount(expected: Int, actual: Int)
    case layerDimensionMismatch(layerIndex: Int, expectedInputs: Int, expectedOutputs: Int, actualInputs: Int, actualOutputs: Int)
    case inputDimensionMismatch(expected: Int, actual: Int)
    case outputDimensionMismatch(expected: Int, actual: Int)
    case datasetSizeMismatch(inputs: Int, expectedOutputs: Int)
    case invalidHyperparameter(name: String, reason: String)
}

extension NeuralNetworkError: LocalizedError {
    public var errorDescription: String? {
        switch self {
        case .invalidLayerStructure(let reason):
            return "Invalid layer structure: \(reason)"
        case .invalidWeightsCount(let expected, let actual):
            return "Invalid weights count: expected \(expected), got \(actual)"
        case .layerDimensionMismatch(let index, let expIn, let expOut, let actIn, let actOut):
            return "Layer \(index) dimension mismatch: expected \(expIn)x\(expOut), got \(actIn)x\(actOut)"
        case .inputDimensionMismatch(let expected, let actual):
            return "Input dimension mismatch: expected \(expected), got \(actual)"
        case .outputDimensionMismatch(let expected, let actual):
            return "Output dimension mismatch: expected \(expected), got \(actual)"
        case .datasetSizeMismatch(let inputs, let expectedOutputs):
            return "Dataset size mismatch: \(inputs) input rows vs. \(expectedOutputs) expected output rows"
        case .invalidHyperparameter(let name, let reason):
            return "Invalid hyperparameter '\(name)': \(reason)"
        }
    }
}
