import Foundation

/// Deterministic SplitMix64 pseudo-random number generator for reproducible
/// dataset generation, shuffling, train/test splits, and weight initialization.
public struct SeededRandomNumberGenerator: RandomNumberGenerator, Sendable {
  private var state: UInt64

  public init(seed: UInt64) {
    self.state = seed
  }

  public mutating func next() -> UInt64 {
    state &+= 0x9e3779b97f4a7c15
    var z = state
    z = (z ^ (z >> 30)) &* 0xbf58476d1ce4e5b9
    z = (z ^ (z >> 27)) &* 0x94d049bb133111eb
    return z ^ (z >> 31)
  }

  /// Returns a standard normal random variate using the Box-Muller transform.
  public mutating func nextGaussian(mean: Double = 0.0, standardDeviation: Double = 1.0) -> Double {
    let u1 = max(Double.random(in: 0.0..<1.0, using: &self), 1e-12)
    let u2 = Double.random(in: 0.0..<1.0, using: &self)
    let z0 = sqrt(-2.0 * log(u1)) * cos(2.0 * .pi * u2)
    return mean + z0 * standardDeviation
  }
}
