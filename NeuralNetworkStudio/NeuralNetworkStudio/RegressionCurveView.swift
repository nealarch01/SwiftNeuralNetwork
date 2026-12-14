import Charts
import NeuralNetwork
import NeuralNetworkDatasets
import SwiftUI

/// Renders 1D regression datasets with train/test points and the live predicted curve.
struct RegressionCurveView: View {
  let network: NeuralNetwork
  let split: DatasetSplit
  let appendBiasInput: Bool

  private struct CurvePoint: Identifiable {
    let id: Int
    let x: Double
    let y: Double
  }

  private var predictedCurve: [CurvePoint] {
    let xs = split.dataset.samples.compactMap { $0.inputs.first }
    let minX = xs.min() ?? -1.0
    let maxX = xs.max() ?? 1.0
    let steps = 100
    return (0...steps).compactMap { index in
      let x = minX + (maxX - minX) * Double(index) / Double(steps)
      let input = appendBiasInput ? [x, 1.0] : [x]
      guard let y = try? network.predict(input).first else { return nil }
      return CurvePoint(id: index, x: x, y: y)
    }
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 10) {
      HStack {
        VStack(alignment: .leading, spacing: 2) {
          Text("Function Approximation")
            .font(.headline)
          Text("Blue = Train • Orange = Test • Purple line = Network prediction")
            .font(.caption)
            .foregroundStyle(.secondary)
        }
        Spacer()
      }

      Chart {
        ForEach(split.train) { sample in
          if let x = sample.inputs.first, let y = sample.targets.first {
            PointMark(
              x: .value("x", x),
              y: .value("y", y)
            )
            .foregroundStyle(.blue.opacity(0.65))
            .symbolSize(26)
          }
        }

        if !split.usesSharedEvaluationSet {
          ForEach(split.test) { sample in
            if let x = sample.inputs.first, let y = sample.targets.first {
              PointMark(
                x: .value("x", x),
                y: .value("y", y)
              )
              .foregroundStyle(.orange)
              .symbol(.diamond)
              .symbolSize(34)
            }
          }
        }

        ForEach(predictedCurve) { point in
          LineMark(
            x: .value("x", point.x),
            y: .value("y", point.y)
          )
          .foregroundStyle(.purple)
          .lineStyle(StrokeStyle(lineWidth: 2.5))
        }
      }
      .chartYScale(domain: 0.0...1.0)
      .chartXAxisLabel(split.dataset.featureNames.first ?? "x")
      .chartYAxisLabel(split.dataset.targetNames.first ?? "y")
      .frame(height: 320)
    }
    .padding()
    .background(.background.secondary, in: RoundedRectangle(cornerRadius: 12))
  }
}
