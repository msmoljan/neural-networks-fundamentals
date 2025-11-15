class Network:
    def __init__(self, layers):
        self.layers = layers

    def forward(self, inputs):
        current_inputs = inputs
        for layer in self.layers:
            current_inputs = layer.forward(inputs=current_inputs, activation=True)
        return current_inputs
