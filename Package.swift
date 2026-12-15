// swift-tools-version: 6.4
// The swift-tools-version declares the minimum version of Swift required to build this package.

import PackageDescription

let package = Package(
    name: "NeuralNetwork",
    products: [
        .library(
            name: "NeuralNetwork",
            targets: ["NeuralNetwork"]),
    ],
    targets: [
        .target(
            name: "NeuralNetwork"),
        .testTarget(
            name: "NeuralNetworkTests",
            dependencies: ["NeuralNetwork"]),
    ]
)
