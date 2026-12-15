import NeuralNetwork
import NeuralNetworkDatasets
import SwiftUI

/// Renders a live 2D decision boundary heatmap overlaid with train & test samples,
/// plus an interactive pointer probe showing live predictions at any coordinate.
struct DecisionBoundaryView: View {
  let network: NeuralNetwork
  let split: DatasetSplit
  let appendBiasInput: Bool

  @State private var hoveredCoordinate: (x: Double, y: Double, output: [Double])?

  private let gridResolution = 46

  private var bounds: (minX: Double, maxX: Double, minY: Double, maxY: Double) {
    let allSamples = split.dataset.samples
    guard !allSamples.isEmpty else { return (-1.2, 1.2, -1.2, 1.2) }
    let xs = allSamples.map { $0.inputs[0] }
    let ys = allSamples.map { $0.inputs[1] }
    let minX = (xs.min() ?? -1)
    let maxX = (xs.max() ?? 1)
    let minY = (ys.min() ?? -1)
    let maxY = (ys.max() ?? 1)
    let padX = max(0.25, (maxX - minX) * 0.18)
    let padY = max(0.25, (maxY - minY) * 0.18)
    return (minX - padX, maxX + padX, minY - padY, maxY + padY)
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 10) {
      HStack {
        VStack(alignment: .leading, spacing: 2) {
          Text("Decision Boundary")
            .font(.headline)
          Text("Filled circles = Train (\(split.train.count)) • Diamonds = Test (\(split.test.count))")
            .font(.caption)
            .foregroundStyle(.secondary)
        }
        Spacer()
        if let probe = hoveredCoordinate {
          let formattedOutput = probe.output.map { String(format: "%.2f", $0) }.joined(separator: ", ")
          Text("(\(String(format: "%.2f", probe.x)), \(String(format: "%.2f", probe.y))) → [\(formattedOutput)]")
            .font(.system(.caption, design: .monospaced))
            .padding(.horizontal, 8)
            .padding(.vertical, 4)
            .background(.quaternary, in: Capsule())
        } else {
          Text("Hover to probe predictions")
            .font(.caption)
            .foregroundStyle(.tertiary)
        }
      }

      GeometryReader { geometry in
        let size = geometry.size
        let rectBounds = bounds

        Canvas { context, canvasSize in
          drawHeatmap(in: &context, size: canvasSize, bounds: rectBounds)
          drawAxes(in: &context, size: canvasSize, bounds: rectBounds)
          drawSamples(
            split.train,
            isTest: false,
            in: &context,
            size: canvasSize,
            bounds: rectBounds
          )
          if !split.usesSharedEvaluationSet {
            drawSamples(
              split.test,
              isTest: true,
              in: &context,
              size: canvasSize,
              bounds: rectBounds
            )
          }
        }
        .clipShape(RoundedRectangle(cornerRadius: 10))
        .overlay(
          RoundedRectangle(cornerRadius: 10)
            .strokeBorder(.separator, lineWidth: 1)
        )
        .onContinuousHover { phase in
          switch phase {
          case .active(let location):
            let x = rectBounds.minX + (location.x / max(size.width, 1)) * (rectBounds.maxX - rectBounds.minX)
            let y = rectBounds.maxY - (location.y / max(size.height, 1)) * (rectBounds.maxY - rectBounds.minY)
            let input = appendBiasInput ? [x, y, 1.0] : [x, y]
            if let out = try? network.predict(input) {
              hoveredCoordinate = (x, y, out)
            }
          case .ended:
            hoveredCoordinate = nil
          }
        }
      }
      .frame(height: 320)
    }
    .padding()
    .background(.background.secondary, in: RoundedRectangle(cornerRadius: 12))
  }

  private func drawHeatmap(
    in context: inout GraphicsContext,
    size: CGSize,
    bounds: (minX: Double, maxX: Double, minY: Double, maxY: Double)
  ) {
    let cellW = size.width / CGFloat(gridResolution)
    let cellH = size.height / CGFloat(gridResolution)
    let dx = bounds.maxX - bounds.minX
    let dy = bounds.maxY - bounds.minY

    for row in 0..<gridResolution {
      let y = bounds.maxY - (Double(row) + 0.5) / Double(gridResolution) * dy
      for col in 0..<gridResolution {
        let x = bounds.minX + (Double(col) + 0.5) / Double(gridResolution) * dx
        let input = appendBiasInput ? [x, y, 1.0] : [x, y]
        guard let output = try? network.predict(input) else { continue }

        let color = heatmapColor(for: output)
        let rect = CGRect(
          x: CGFloat(col) * cellW,
          y: CGFloat(row) * cellH,
          width: cellW + 0.6,
          height: cellH + 0.6
        )
        context.fill(Path(rect), with: .color(color))
      }
    }
  }

  private func drawAxes(
    in context: inout GraphicsContext,
    size: CGSize,
    bounds: (minX: Double, maxX: Double, minY: Double, maxY: Double)
  ) {
    let axisColor = Color.primary.opacity(0.18)
    if bounds.minX < 0 && bounds.maxX > 0 {
      let xPos = CGFloat((0.0 - bounds.minX) / (bounds.maxX - bounds.minX)) * size.width
      var path = Path()
      path.move(to: CGPoint(x: xPos, y: 0))
      path.addLine(to: CGPoint(x: xPos, y: size.height))
      context.stroke(path, with: .color(axisColor), style: StrokeStyle(lineWidth: 1, dash: [4, 4]))
    }
    if bounds.minY < 0 && bounds.maxY > 0 {
      let yPos = CGFloat((bounds.maxY - 0.0) / (bounds.maxY - bounds.minY)) * size.height
      var path = Path()
      path.move(to: CGPoint(x: 0, y: yPos))
      path.addLine(to: CGPoint(x: size.width, y: yPos))
      context.stroke(path, with: .color(axisColor), style: StrokeStyle(lineWidth: 1, dash: [4, 4]))
    }
  }

  private func drawSamples(
    _ samples: [DataSample],
    isTest: Bool,
    in context: inout GraphicsContext,
    size: CGSize,
    bounds: (minX: Double, maxX: Double, minY: Double, maxY: Double)
  ) {
    let dx = max(bounds.maxX - bounds.minX, 1e-6)
    let dy = max(bounds.maxY - bounds.minY, 1e-6)

    for sample in samples where sample.inputs.count >= 2 {
      let px = CGFloat((sample.inputs[0] - bounds.minX) / dx) * size.width
      let py = CGFloat((bounds.maxY - sample.inputs[1]) / dy) * size.height
      let color = classColor(forTargets: sample.targets)

      if isTest {
        let r: CGFloat = 5.5
        var diamond = Path()
        diamond.move(to: CGPoint(x: px, y: py - r))
        diamond.addLine(to: CGPoint(x: px + r, y: py))
        diamond.addLine(to: CGPoint(x: px, y: py + r))
        diamond.addLine(to: CGPoint(x: px - r, y: py))
        diamond.closeSubpath()
        context.fill(diamond, with: .color(color))
        context.stroke(diamond, with: .color(.black.opacity(0.85)), lineWidth: 1.5)
      } else {
        let r: CGFloat = 4.5
        let circle = Path(ellipseIn: CGRect(x: px - r, y: py - r, width: r * 2, height: r * 2))
        context.fill(circle, with: .color(color))
        context.stroke(circle, with: .color(.white.opacity(0.9)), lineWidth: 1.2)
      }
    }
  }

  private func heatmapColor(for output: [Double]) -> Color {
    switch split.dataset.taskKind {
    case .binaryClassification:
      let p = min(max(output.first ?? 0.5, 0.0), 1.0)
      // Blue (0.0) -> light neutral (0.5) -> Orange (1.0)
      if p >= 0.5 {
        let t = (p - 0.5) * 2.0
        return Color(
          red: 0.96,
          green: 0.96 - 0.38 * t,
          blue: 0.96 - 0.78 * t,
          opacity: 0.25 + 0.55 * t
        )
      } else {
        let t = (0.5 - p) * 2.0
        return Color(
          red: 0.96 - 0.76 * t,
          green: 0.96 - 0.44 * t,
          blue: 0.96,
          opacity: 0.25 + 0.55 * t
        )
      }

    case .multiClassClassification:
      let winner = NetworkEvaluator.argmax(output)
      let confidence = min(max(output[winner], 0.0), 1.0)
      return paletteColor(forClass: winner).opacity(0.18 + 0.45 * confidence)

    case .regression:
      let v = min(max(output.first ?? 0.5, 0.0), 1.0)
      return Color.purple.opacity(0.15 + 0.55 * v)
    }
  }

  private func classColor(forTargets targets: [Double]) -> Color {
    switch split.dataset.taskKind {
    case .binaryClassification:
      return (targets.first ?? 0.0) >= 0.5 ? Color.orange : Color.blue
    case .multiClassClassification:
      return paletteColor(forClass: NetworkEvaluator.argmax(targets))
    case .regression:
      return Color.purple
    }
  }

  private func paletteColor(forClass index: Int) -> Color {
    let palette: [Color] = [.blue, .orange, .green, .purple, .pink, .teal]
    return palette[index % palette.count]
  }
}
