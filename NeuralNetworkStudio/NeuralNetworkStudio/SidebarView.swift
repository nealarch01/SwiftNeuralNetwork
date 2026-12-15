import NeuralNetworkDatasets
import SwiftUI

struct SidebarView: View {
  @Bindable var session: TrainingSessionModel

  var body: some View {
    List {
      Section("Datasets") {
        ForEach(Array(session.datasets.enumerated()), id: \.element.id) { index, dataset in
          datasetRow(dataset, stepNumber: index + 1)
        }
      }

      Section("Parameters") {
        VStack(alignment: .leading, spacing: 6) {
          HStack {
            Text("Hidden Neurons")
            InfoPopoverButton(
              title: "Hidden Neurons",
              explanation: "Neurons in the hidden layer let the network learn curved and non-linear boundaries. Too few may underfit; more neurons add capacity."
            )
            Spacer()
            Text("\(session.hiddenNeuronCount)")
              .font(.system(.caption, design: .monospaced))
              .foregroundStyle(.secondary)
          }

          Slider(
            value: Binding(
              get: { Double(session.hiddenNeuronCount) },
              set: { session.updateHiddenNeuronCount(Int($0.rounded())) }
            ),
            in: 1...16,
            step: 1
          )
          .disabled(session.status.isRunning)

          HStack {
            Text("Topology")
              .font(.caption2)
              .foregroundStyle(.secondary)
            Spacer()
            Text(session.layerStructure.map(String.init).joined(separator: " → "))
              .font(.system(.caption2, design: .monospaced))
              .foregroundStyle(.secondary)
          }
        }
        .padding(.vertical, 2)

        VStack(alignment: .leading, spacing: 6) {
          HStack {
            Text("Learning Rate")
            InfoPopoverButton(
              title: "Learning Rate",
              explanation: "Controls how aggressively weights are updated after each mistake. Higher values learn faster but can overshoot; lower values are steadier but slower."
            )
            Spacer()
            Text(String(format: "%.2f", session.learningRate))
              .font(.system(.caption, design: .monospaced))
              .foregroundStyle(.secondary)
          }

          Slider(value: $session.learningRate, in: 0.01...1.5, step: 0.01)
            .disabled(session.status.isRunning)
        }
        .padding(.vertical, 2)
      }
    }
    .listStyle(.sidebar)
  }

  private func datasetRow(_ dataset: Dataset, stepNumber: Int) -> some View {
    let isSelected = dataset.id == session.selectedDatasetID
    return Button {
      session.selectDataset(id: dataset.id)
    } label: {
      HStack(spacing: 8) {
        Image(systemName: iconName(for: dataset))
          .foregroundStyle(isSelected ? .white : .accentColor)
          .frame(width: 18)

        VStack(alignment: .leading, spacing: 2) {
          Text("\(stepNumber). \(dataset.name)")
            .font(.callout)
            .fontWeight(isSelected ? .semibold : .regular)
            .lineLimit(1)
          Text(dataset.taskKind.displayName)
            .font(.caption2)
            .foregroundStyle(isSelected ? AnyShapeStyle(.white.opacity(0.85)) : AnyShapeStyle(.secondary))
        }
        Spacer()
      }
      .padding(.vertical, 4)
      .padding(.horizontal, 6)
      .background(
        RoundedRectangle(cornerRadius: 6)
          .fill(isSelected ? Color.accentColor : Color.clear)
      )
      .foregroundStyle(isSelected ? .white : .primary)
      .contentShape(Rectangle())
    }
    .buttonStyle(.plain)
    .disabled(session.status.isRunning)
  }

  private func iconName(for dataset: Dataset) -> String {
    switch dataset.visualizationKind {
    case .plane2D:
      "circle.hexagongrid"
    case .curve1D:
      "waveform.path.ecg"
    case .tabular:
      "tablecells"
    }
  }
}

/// Compact `?` button that shows a brief ML concept explanation in a popover.
struct InfoPopoverButton: View {
  let title: String
  let explanation: String

  @State private var isPresented = false

  var body: some View {
    Button {
      isPresented.toggle()
    } label: {
      Image(systemName: "questionmark.circle")
        .font(.caption)
        .foregroundStyle(.secondary)
    }
    .buttonStyle(.plain)
    .popover(isPresented: $isPresented, arrowEdge: .trailing) {
      VStack(alignment: .leading, spacing: 6) {
        Text(title)
          .font(.headline)
        Text(explanation)
          .font(.callout)
          .foregroundStyle(.secondary)
          .fixedSize(horizontal: false, vertical: true)
      }
      .padding(14)
      .frame(width: 260)
    }
  }
}
