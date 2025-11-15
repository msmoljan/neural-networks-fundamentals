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
                layer_inputs, layer_outputs = self._forward_propagation_with_caching(inputs)
                self._backward_propagation_and_update(layer_inputs, layer_outputs, target, learning_rate)

    def _forward_propagation_with_caching(self, inputs):
        layer_inputs = [inputs]
        layer_outputs = []

        current_inputs = inputs
        for layer in self.layers:
            outputs = layer.forward(inputs=current_inputs, activation=True)
            layer_outputs.append(outputs)
            current_inputs = outputs
            layer_inputs.append(outputs)

        return layer_inputs, layer_outputs

    def _backward_propagation_and_update(self, layer_inputs, layer_outputs, target, learning_rate):
        output_errors = self._compute_output_errors(layer_outputs[-1], target)
        next_deltas = None

        for layer_index in range(len(self.layers) - 1, -1, -1):
            layer = self.layers[layer_index]
            layer_output = layer_outputs[layer_index]
            layer_input = layer_inputs[layer_index]

            if layer_index == len(self.layers) - 1:
                deltas = self._compute_output_layer_deltas(output_errors, layer_output, layer)
            else:
                deltas = self._compute_hidden_layer_deltas(next_deltas, layer_output, layer, self.layers[layer_index + 1])

            self._update_layer_weights(layer, deltas, layer_input, learning_rate)
            next_deltas = deltas

    def _compute_output_errors(self, output_layer_outputs, target):
        return [-2.0 * (target - output) for output in output_layer_outputs]

    def _compute_output_layer_deltas(self, output_errors, layer_output, layer):
        return [error * neuron.sigmoid_derivative(output)
                for error, output, neuron in zip(output_errors, layer_output, layer.neurons)]

    def _compute_hidden_layer_deltas(self, next_layer_deltas, layer_output, layer, next_layer):
        deltas = []
        for neuron_index, neuron in enumerate(layer.neurons):
            error = sum(next_layer_deltas[i] * next_layer.neurons[i].weights[neuron_index]
                       for i in range(len(next_layer.neurons)))
            delta = error * neuron.sigmoid_derivative(layer_output[neuron_index])
            deltas.append(delta)
        return deltas

    def _update_layer_weights(self, layer, deltas, layer_input, learning_rate):
        for neuron_index, neuron in enumerate(layer.neurons):
            weight_gradients = [deltas[neuron_index] * input_value for input_value in layer_input]
            bias_gradient = deltas[neuron_index]
            neuron.update_weights(weight_gradients=weight_gradients,
                                bias_gradient=bias_gradient,
                                learning_rate=learning_rate)
