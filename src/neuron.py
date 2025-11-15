import math


class Neuron:
    def __init__(self, weights, bias):
        self.weights = weights
        self.bias = bias

    def forward(self, inputs, activation=False):
        weighted_sum = sum(input_value * weight for input_value, weight in zip(inputs, self.weights))
        output = weighted_sum + self.bias

        if activation:
            return self._sigmoid(output)

        return output

    def _sigmoid(self, value):
        return 1.0 / (1.0 + math.exp(-value))

    def sigmoid_derivative(self, sigmoid_output):
        return sigmoid_output * (1.0 - sigmoid_output)
