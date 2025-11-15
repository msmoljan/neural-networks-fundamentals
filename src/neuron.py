class Neuron:
    def __init__(self, weights, bias):
        self.weights = weights
        self.bias = bias

    def forward(self, inputs):
        weighted_sum = sum(input_value * weight for input_value, weight in zip(inputs, self.weights))
        return weighted_sum + self.bias
