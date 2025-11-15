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


if __name__ == '__main__':
    unittest.main()
