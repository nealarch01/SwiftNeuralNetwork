/// Metrics recorded at the end of a single training epoch.
public struct EpochMetrics: Equatable, Sendable {
    public let epoch: Int
    public let error: Double

    public init(epoch: Int, error: Double) {
        self.epoch = epoch
        self.error = error
    }
}

/// Summary returned when a training run completes.
public struct TrainingResult: Equatable, Sendable {
    public let epochsRun: Int
    public let finalError: Double
    public let reachedTargetError: Bool

    public init(epochsRun: Int, finalError: Double, reachedTargetError: Bool) {
        self.epochsRun = epochsRun
        self.finalError = finalError
        self.reachedTargetError = reachedTargetError
    }
}

/// Reusable transient buffers used during training so forward/backward passes
/// perform no per-sample heap allocations and never pollute model state.
struct TrainingWorkspace {
    var activations: [[Double]]
    var deltas: [[Double]]
    var errors: [[Double]]

    init(layerStructure: [Int]) {
        self.activations = layerStructure.map { Array(repeating: 0.0, count: $0) }
        self.deltas = layerStructure.dropFirst().map { Array(repeating: 0.0, count: $0) }
        self.errors = layerStructure.dropFirst().map { Array(repeating: 0.0, count: $0) }
    }
}
