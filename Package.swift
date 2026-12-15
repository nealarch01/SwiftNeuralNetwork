// swift-tools-version: 6.4
// The swift-tools-version declares the minimum version of Swift required to build this package.

import PackageDescription

let package = Package(
  name: "NeuralNetwork",
  platforms: [
    .macOS(.v14)
  ],
  products: [
    .library(
      name: "NeuralNetwork",
      targets: ["NeuralNetwork"]),
    .library(
      name: "NeuralNetworkDatasets",
      targets: ["NeuralNetworkDatasets"]),
  ],
  targets: [
    .target(
      name: "NeuralNetwork"),
    .target(
      name: "NeuralNetworkDatasets",
      dependencies: ["NeuralNetwork"],
      resources: [
        .process("Resources")
      ]),
    .testTarget(
      name: "NeuralNetworkTests",
      dependencies: ["NeuralNetwork", "NeuralNetworkDatasets"]),
  ]
)
