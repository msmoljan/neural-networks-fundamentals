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

    def compute_gradients(self, inputs, target, prediction):
        loss_derivative = -2.0 * (target - prediction)
        sigmoid_derivative_value = self.sigmoid_derivative(prediction)
        delta = loss_derivative * sigmoid_derivative_value

        weight_gradients = [delta * input_value for input_value in inputs]
        bias_gradient = delta

        return weight_gradients, bias_gradient

    def update_weights(self, weight_gradients, bias_gradient, learning_rate):
        self.weights = [weight - learning_rate * gradient for weight, gradient in zip(self.weights, weight_gradients)]
        self.bias = self.bias - learning_rate * bias_gradient

    def train(self, training_data, learning_rate, epochs):
        for epoch in range(epochs):
            for inputs, target in training_data:
                prediction = self.forward(inputs, activation=True)
                weight_gradients, bias_gradient = self.compute_gradients(inputs, target, prediction)
                self.update_weights(weight_gradients, bias_gradient, learning_rate)
