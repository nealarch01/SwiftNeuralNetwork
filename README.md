# SwiftNeuralNetwork

A comprehensive artificial neural network implementation in Swift, designed for educational purposes and lightweight machine learning tasks.

## Overview

SwiftNeuralNetwork is a pure Swift implementation of a feedforward neural network with backpropagation. It provides a clean, easy-to-understand API for creating, training, and using neural networks in Swift applications, iOS apps, macOS applications, and other Swift-based projects.

## Features

- **Pure Swift Implementation**: No external dependencies, works across all Swift platforms
- **Flexible Architecture**: Support for multiple hidden layers and customizable network topology
- **Backpropagation Learning**: Efficient gradient descent-based training algorithm
- **Activation Functions**: Multiple activation function options (sigmoid, tanh, ReLU, etc.)
- **Easy-to-Use API**: Simple and intuitive interface for network creation and training
- **Educational Focus**: Well-documented code suitable for learning neural network concepts

## Installation

### Swift Package Manager

Add SwiftNeuralNetwork to your project using Swift Package Manager:

1. In Xcode, go to **File → Add Package Dependencies**
2. Enter the repository URL:
   ```
   https://github.com/nealarch01/SwiftNeuralNetwork
   ```
3. Select the version you want to use
4. Click **Add Package**

### Manual Integration

Alternatively, you can manually integrate the package:

1. Clone the repository:
   ```bash
   git clone https://github.com/nealarch01/SwiftNeuralNetwork.git
   ```
2. Drag the `Sources` folder into your Xcode project

## Usage

### Basic Example

```swift
import SwiftNeuralNetwork

// Create a neural network with 2 input neurons, 3 hidden neurons, and 1 output neuron
let network = NeuralNetwork(layers: [2, 3, 1])

// Prepare training data
let inputs: [[Double]] = [[0, 0], [0, 1], [1, 0], [1, 1]]
let targets: [[Double]] = [[0], [1], [1], [0]] // XOR function

// Train the network
for epoch in 0..<10000 {
    for (input, target) in zip(inputs, targets) {
        network.train(input: input, target: target, learningRate: 0.1)
    }
}

// Test the trained network
for input in inputs {
    let output = network.predict(input: input)
    print("Input: \(input), Output: \(output)")
}
```

### Advanced Configuration

```swift
import SwiftNeuralNetwork

// Create a more complex network
let complexNetwork = NeuralNetwork(
    layers: [4, 8, 6, 2],
    activationFunction: .relu,
    outputActivation: .sigmoid
)

// Custom training loop with validation
func trainWithValidation(
    network: NeuralNetwork,
    trainData: [(input: [Double], target: [Double])],
    validationData: [(input: [Double], target: [Double])],
    epochs: Int,
    learningRate: Double
) {
    for epoch in 0..<epochs {
        // Training phase
        for (input, target) in trainData {
            network.train(input: input, target: target, learningRate: learningRate)
        }
        
        // Validation phase
        if epoch % 100 == 0 {
            let validationError = calculateValidationError(network, validationData)
            print("Epoch \(epoch), Validation Error: \(validationError)")
        }
    }
}
```

## API Reference

### NeuralNetwork Class

#### Initializers
- `init(layers: [Int])` - Create a network with specified layer sizes
- `init(layers: [Int], activationFunction: ActivationFunction, outputActivation: ActivationFunction)` - Create a network with custom activation functions

#### Methods
- `predict(input: [Double]) -> [Double]` - Make a prediction with the current network
- `train(input: [Double], target: [Double], learningRate: Double)` - Train the network with a single example
- `calculateError(input: [Double], target: [Double]) -> Double` - Calculate the error for a given input/target pair

### Supported Activation Functions
- `.sigmoid` - Sigmoid function (default)
- `.tanh` - Hyperbolic tangent
- `.relu` - Rectified Linear Unit
- `.leakyRelu` - Leaky ReLU
- `.linear` - Linear activation (no transformation)

## Requirements

- Swift 5.0+
- iOS 13.0+ / macOS 10.15+ / tvOS 13.0+ / watchOS 6.0+
- Xcode 12.0+

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Author

**nealarch01** - [GitHub Profile](https://github.com/nealarch01)

## Acknowledgments

- Inspired by various neural network implementations and educational resources
- Built for educational purposes to help others understand neural network concepts
- Thanks to the Swift community for providing excellent tools and documentation
