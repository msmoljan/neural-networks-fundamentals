import unittest
import math
from neuron import Neuron


class TestNeuron(unittest.TestCase):
    def test_forward_pass_computes_weighted_sum(self):
        weights = [0.5, 0.3]
        bias = 0.1
        neuron = Neuron(weights, bias)

        inputs = [1.0, 2.0]

        output = neuron.forward(inputs)

        expected_output = 1.0 * 0.5 + 2.0 * 0.3 + 0.1
        self.assertAlmostEqual(output, expected_output)

    def test_forward_pass_with_activation_applies_sigmoid(self):
        weights = [0.5, 0.3]
        bias = 0.0
        neuron = Neuron(weights, bias)

        inputs = [0.0, 0.0]

        output = neuron.forward(inputs, activation=True)

        expected_output = 1.0 / (1.0 + math.exp(-0.0))
        self.assertAlmostEqual(output, expected_output)

    def test_sigmoid_with_positive_input(self):
        weights = [1.0, 1.0]
        bias = 0.0
        neuron = Neuron(weights, bias)

        inputs = [1.0, 1.0]

        output = neuron.forward(inputs, activation=True)

        expected_output = 1.0 / (1.0 + math.exp(-2.0))
        self.assertAlmostEqual(output, expected_output)

    def test_sigmoid_with_negative_input(self):
        weights = [1.0, 1.0]
        bias = -3.0
        neuron = Neuron(weights, bias)

        inputs = [0.5, 0.5]

        output = neuron.forward(inputs, activation=True)

        expected_output = 1.0 / (1.0 + math.exp(-(-2.0)))
        self.assertAlmostEqual(output, expected_output)

    def test_sigmoid_derivative(self):
        weights = [1.0]
        bias = 0.0
        neuron = Neuron(weights, bias)

        sigmoid_output = 0.5

        derivative = neuron.sigmoid_derivative(sigmoid_output)

        expected_derivative = 0.5 * (1.0 - 0.5)
        self.assertAlmostEqual(derivative, expected_derivative)

    def test_sigmoid_derivative_with_high_value(self):
        weights = [1.0]
        bias = 0.0
        neuron = Neuron(weights, bias)

        sigmoid_output = 0.8

        derivative = neuron.sigmoid_derivative(sigmoid_output)

        expected_derivative = 0.8 * (1.0 - 0.8)
        self.assertAlmostEqual(derivative, expected_derivative)

    def test_sigmoid_derivative_with_low_value(self):
        weights = [1.0]
        bias = 0.0
        neuron = Neuron(weights, bias)

        sigmoid_output = 0.2

        derivative = neuron.sigmoid_derivative(sigmoid_output)

        expected_derivative = 0.2 * (1.0 - 0.2)
        self.assertAlmostEqual(derivative, expected_derivative)

    def test_compute_gradients(self):
        weights = [0.5, 0.3]
        bias = 0.0
        neuron = Neuron(weights, bias)

        inputs = [1.0, 1.0]
        target = 1.0
        prediction = 0.689

        weight_gradients, bias_gradient = neuron.compute_gradients(inputs, target, prediction)

        sigmoid_deriv = prediction * (1.0 - prediction)
        loss_deriv = -2.0 * (target - prediction)
        delta = loss_deriv * sigmoid_deriv

        expected_weight_gradients = [delta * 1.0, delta * 1.0]
        expected_bias_gradient = delta

        self.assertAlmostEqual(weight_gradients[0], expected_weight_gradients[0], places=5)
        self.assertAlmostEqual(weight_gradients[1], expected_weight_gradients[1], places=5)
        self.assertAlmostEqual(bias_gradient, expected_bias_gradient, places=5)

    def test_update_weights(self):
        weights = [0.5, 0.3]
        bias = 0.1
        neuron = Neuron(weights, bias)

        weight_gradients = [0.2, -0.1]
        bias_gradient = 0.15
        learning_rate = 0.1

        neuron.update_weights(weight_gradients, bias_gradient, learning_rate)

        expected_weights = [0.5 - 0.1 * 0.2, 0.3 - 0.1 * (-0.1)]
        expected_bias = 0.1 - 0.1 * 0.15

        self.assertAlmostEqual(neuron.weights[0], expected_weights[0])
        self.assertAlmostEqual(neuron.weights[1], expected_weights[1])
        self.assertAlmostEqual(neuron.bias, expected_bias)

    def test_train_on_and_gate(self):
        weights = [0.5, 0.3]
        bias = -0.2
        neuron = Neuron(weights, bias)

        training_data = [
            ([0.0, 0.0], 0.0),
            ([0.0, 1.0], 0.0),
            ([1.0, 0.0], 0.0),
            ([1.0, 1.0], 1.0)
        ]
        learning_rate = 0.5
        epochs = 1000

        neuron.train(training_data, learning_rate, epochs)

        for inputs, target in training_data:
            prediction = neuron.forward(inputs, activation=True)
            self.assertAlmostEqual(prediction, target, delta=0.1)


if __name__ == '__main__':
    unittest.main()
