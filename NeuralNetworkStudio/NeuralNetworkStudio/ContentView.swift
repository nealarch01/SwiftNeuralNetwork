import NeuralNetworkDatasets
import SwiftUI

struct ContentView: View {
  @Bindable var session: TrainingSessionModel

  var body: some View {
    NavigationSplitView {
      SidebarView(session: session)
        .navigationSplitViewColumnWidth(min: 250, ideal: 280, max: 320)
    } detail: {
      ScrollView {
        VStack(alignment: .leading, spacing: 18) {
          headerBanner
          kpiStrip

          HStack(alignment: .top, spacing: 16) {
            primaryVisualCard
              .frame(maxWidth: .infinity)

            LossChartView(
              history: session.lossHistory,
              baselineTestMSE: session.baselineTestMetrics?.mse,
              usesSharedEvaluationSet: session.split.usesSharedEvaluationSet
            )
            .frame(maxWidth: .infinity)
          }
        }
        .padding(20)
        .frame(maxWidth: .infinity, alignment: .topLeading)
      }
      .frame(maxWidth: .infinity, maxHeight: .infinity)
      .navigationTitle(session.selectedDataset.name)
      .navigationSubtitle(session.selectedDataset.taskKind.displayName)
      .toolbar {
        ToolbarItemGroup(placement: .primaryAction) {
          statusPill

          Button {
            session.resetNetwork()
          } label: {
            Label("Reset", systemImage: "arrow.counterclockwise")
          }
          .disabled(session.status.isRunning)

          Button {
            session.stepEpochs(25)
          } label: {
            Label("Step +25", systemImage: "forward.frame")
          }
          .disabled(session.status.isRunning)
        }

        ToolbarSpacer(.fixed)

        ToolbarItem(placement: .primaryAction) {
          if session.status.isRunning {
            Button {
              session.stopTraining()
            } label: {
              Label("Stop", systemImage: "stop.fill")
            }
            .tint(.red)
          } else {
            Button {
              session.startTraining()
            } label: {
              Label("Train", systemImage: "play.fill")
            }
            .buttonStyle(.borderedProminent)
          }
        }
      }
    }
  }

  // MARK: - Subviews

  private var headerBanner: some View {
    VStack(alignment: .leading, spacing: 6) {
      HStack(spacing: 8) {
        Text(session.selectedDataset.name)
          .font(.title2)
          .fontWeight(.semibold)

        Text(session.selectedDataset.taskKind.displayName)
          .font(.caption)
          .fontWeight(.medium)
          .padding(.horizontal, 8)
          .padding(.vertical, 3)
          .background(Color.accentColor.opacity(0.15), in: Capsule())
          .foregroundStyle(Color.accentColor)

        Spacer()
      }

      Text(session.selectedDataset.summary)
        .font(.callout)
        .foregroundStyle(.secondary)
        .fixedSize(horizontal: false, vertical: true)
    }
    .frame(maxWidth: .infinity, alignment: .leading)
  }

  private var kpiStrip: some View {
    HStack(spacing: 12) {
      kpiCard(
        title: "Epoch",
        helpText: "One full pass through every example in the training set.",
        value: "\(session.currentEpoch) / \(session.maxEpochs)",
        subtitle: session.split.usesSharedEvaluationSet
          ? "All \(session.split.train.count) samples"
          : "\(session.split.train.count) train • \(session.split.test.count) held-out test"
      )

      kpiCard(
        title: "Loss (MSE)",
        helpText: "Mean Squared Error measures how far predictions are from the expected targets. Lower is better.",
        value: formattedMSE(session.testMetrics?.mse),
        subtitle: baselineDeltaText()
      )

      if let testAcc = session.testMetrics?.accuracy {
        kpiCard(
          title: "Accuracy",
          helpText: "Percentage of examples classified correctly on unseen test data (or all rows for small truth tables).",
          value: String(format: "%.1f%%", testAcc * 100),
          subtitle: baselineAccuracyText()
        )
      } else {
        kpiCard(
          title: "Avg Error (MAE)",
          helpText: "Mean Absolute Error: the average distance between the predicted curve and the true values.",
          value: formattedMSE(session.testMetrics?.mae),
          subtitle: "Lower is closer to the curve"
        )
      }
    }
  }

  @ViewBuilder
  private var primaryVisualCard: some View {
    switch session.selectedDataset.visualizationKind {
    case .plane2D, .tabular:
      DecisionBoundaryView(
        network: session.network,
        split: session.split,
        appendBiasInput: session.appendBiasInput
      )
    case .curve1D:
      RegressionCurveView(
        network: session.network,
        split: session.split,
        appendBiasInput: session.appendBiasInput
      )
    }
  }

  private var statusPill: some View {
    HStack(spacing: 6) {
      Circle()
        .fill(statusColor)
        .frame(width: 8, height: 8)
      Text(session.status.label)
        .font(.caption)
        .fontWeight(.medium)
    }
    .padding(.horizontal, 10)
    .padding(.vertical, 4)
  }

  private var statusColor: Color {
    switch session.status {
    case .idle: .secondary
    case .training: .blue
    case .targetReached, .completed: .green
    case .stopped: .orange
    case .error: .red
    }
  }

  private func kpiCard(title: String, helpText: String, value: String, subtitle: String) -> some View {
    VStack(alignment: .leading, spacing: 4) {
      HStack(spacing: 4) {
        Text(title)
          .font(.caption)
          .foregroundStyle(.secondary)
        InfoPopoverButton(title: title, explanation: helpText)
      }
      Text(value)
        .font(.system(.title3, design: .monospaced))
        .fontWeight(.semibold)
      Text(subtitle)
        .font(.caption2)
        .foregroundStyle(.secondary)
        .lineLimit(1)
    }
    .frame(maxWidth: .infinity, alignment: .leading)
    .padding(.horizontal, 14)
    .padding(.vertical, 10)
    .background(.background.secondary, in: RoundedRectangle(cornerRadius: 10))
  }

  private func formattedMSE(_ value: Double?) -> String {
    guard let value else { return "—" }
    return String(format: "%.4f", value)
  }

  private func baselineDeltaText() -> String {
    guard let base = session.baselineTestMetrics?.mse,
          let current = session.testMetrics?.mse,
          base > 0 else {
      return "vs untrained baseline"
    }
    let pct = (1.0 - current / base) * 100.0
    return String(format: "%.1f%% lower than untrained", pct)
  }

  private func baselineAccuracyText() -> String {
    guard let baseAcc = session.baselineTestMetrics?.accuracy else {
      return "vs untrained"
    }
    return String(format: "Started at %.1f%%", baseAcc * 100)
  }
}
