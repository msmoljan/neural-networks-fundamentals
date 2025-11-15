import random
from neuron import Neuron


class Layer:
    def __init__(self, number_of_neurons, number_of_inputs):
        self.neurons = []
        for _ in range(number_of_neurons):
            weights = [random.uniform(-1.0, 1.0) for _ in range(number_of_inputs)]
            bias = random.uniform(-1.0, 1.0)
            neuron = Neuron(weights, bias)
            self.neurons.append(neuron)

    def forward(self, inputs, activation=False):
        outputs = [neuron.forward(inputs, activation) for neuron in self.neurons]
        return outputs
