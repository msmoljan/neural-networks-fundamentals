class Network:
    def __init__(self, layers):
        self.layers = layers

    def forward(self, inputs):
        current_inputs = inputs
        for layer in self.layers:
            current_inputs = layer.forward(inputs=current_inputs, activation=True)
        return current_inputs

    def train(self, training_data, learning_rate, epochs):
        for epoch in range(epochs):
            for inputs, target in training_data:
                layer_inputs = [inputs]
                layer_outputs = []

                current_inputs = inputs
                for layer in self.layers:
                    outputs = layer.forward(inputs=current_inputs, activation=True)
                    layer_outputs.append(outputs)
                    current_inputs = outputs
                    layer_inputs.append(outputs)

                output_layer_outputs = layer_outputs[-1]
                output_errors = [-2.0 * (target - output) for output in output_layer_outputs]

                for layer_index in range(len(self.layers) - 1, -1, -1):
                    layer = self.layers[layer_index]
                    layer_output = layer_outputs[layer_index]
                    layer_input = layer_inputs[layer_index]

                    if layer_index == len(self.layers) - 1:
                        deltas = [error * neuron.sigmoid_derivative(output)
                                  for error, output, neuron in zip(output_errors, layer_output, layer.neurons)]
                    else:
                        next_layer = self.layers[layer_index + 1]
                        deltas = []
                        for neuron_index, neuron in enumerate(layer.neurons):
                            error = sum(next_deltas[i] * next_layer.neurons[i].weights[neuron_index]
                                       for i in range(len(next_layer.neurons)))
                            delta = error * neuron.sigmoid_derivative(layer_output[neuron_index])
                            deltas.append(delta)

                    for neuron_index, neuron in enumerate(layer.neurons):
                        weight_gradients = [deltas[neuron_index] * input_value for input_value in layer_input]
                        bias_gradient = deltas[neuron_index]
                        neuron.update_weights(weight_gradients=weight_gradients,
                                            bias_gradient=bias_gradient,
                                            learning_rate=learning_rate)

                    next_deltas = deltas
