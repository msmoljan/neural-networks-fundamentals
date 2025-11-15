class Neuron:
    def __init__(self, weights, bias):
        self.weights = weights
        self.bias = bias

    def forward(self, inputs, activation=False):
        weighted_sum = sum(input_value * weight for input_value, weight in zip(inputs, self.weights))
        output = weighted_sum + self.bias

        if activation:
            return 0.5

        return output
