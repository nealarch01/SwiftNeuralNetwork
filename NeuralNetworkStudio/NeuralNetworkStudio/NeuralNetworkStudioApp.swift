import SwiftUI

@main
struct NeuralNetworkStudioApp: App {
  @State private var session = TrainingSessionModel()

  var body: some Scene {
    WindowGroup("NeuralNetwork Studio") {
      ContentView(session: session)
        .frame(minWidth: 1080, minHeight: 700)
    }
    .defaultSize(width: 1280, height: 820)
  }
}
