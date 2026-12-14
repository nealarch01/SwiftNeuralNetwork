import Charts
import SwiftUI

/// Live Train vs Test MSE chart across epochs.
struct LossChartView: View {
  let history: [LossPoint]
  let baselineTestMSE: Double?
  let usesSharedEvaluationSet: Bool

  private struct SeriesPoint: Identifiable {
    let id: String
    let epoch: Int
    let series: String
    let value: Double
  }

  private var plottedPoints: [SeriesPoint] {
    var result: [SeriesPoint] = []
    result.reserveCapacity(history.count * 2)
    for point in history {
      result.append(SeriesPoint(id: "train-\(point.epoch)", epoch: point.epoch, series: "Train Loss", value: point.trainMSE))
      if !usesSharedEvaluationSet {
        result.append(SeriesPoint(id: "test-\(point.epoch)", epoch: point.epoch, series: "Test Loss", value: point.testMSE))
      }
    }
    return result
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 10) {
      VStack(alignment: .leading, spacing: 2) {
        HStack(spacing: 5) {
          Text("Loss Curve (MSE)")
            .font(.headline)
          InfoPopoverButton(
            title: "Loss Curve",
            explanation: "Shows how the network's Mean Squared Error changes over epochs. A downward curve means the network is learning."
          )
        }
        if let first = history.first, let last = history.last, first.trainMSE > 0 {
          let dropPct = (1.0 - last.trainMSE / first.trainMSE) * 100.0
          Text(String(format: "Initial: %.4f → Current: %.4f (%.1f%% lower)", first.trainMSE, last.trainMSE, dropPct))
            .font(.caption)
            .foregroundStyle(.secondary)
        } else {
          Text("Mean squared error over training epochs")
            .font(.caption)
            .foregroundStyle(.secondary)
        }
      }

      if history.isEmpty {
        ContentUnavailableView(
          "No Training Data",
          systemImage: "chart.xyaxis.line",
          description: Text("Click Train or Step to record epoch loss.")
        )
        .frame(height: 320)
      } else {
        Chart {
          if let baseline = baselineTestMSE {
            RuleMark(y: .value("Untrained Baseline", baseline))
              .foregroundStyle(.secondary.opacity(0.5))
              .lineStyle(StrokeStyle(lineWidth: 1, dash: [5, 5]))
              .annotation(position: .top, alignment: .trailing) {
                Text(String(format: "Untrained %.4f", baseline))
                  .font(.caption2)
                  .foregroundStyle(.secondary)
              }
          }

          ForEach(plottedPoints) { point in
            LineMark(
              x: .value("Epoch", point.epoch),
              y: .value("Loss", point.value)
            )
            .foregroundStyle(by: .value("Split", point.series))
            .lineStyle(StrokeStyle(lineWidth: 2))
          }
        }
        .chartForegroundStyleScale([
          "Train Loss": Color.blue,
          "Test Loss": Color.orange,
        ])
        .chartXAxisLabel("Epoch")
        .chartYAxisLabel("MSE")
        .frame(height: 320)
      }
    }
    .padding()
    .background(.background.secondary, in: RoundedRectangle(cornerRadius: 12))
  }
}
