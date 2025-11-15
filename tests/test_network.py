import unittest
from network import Network
from layer import Layer


class TestNetwork(unittest.TestCase):
    def test_forward_pass_through_two_layers(self):
        hidden_layer = Layer(number_of_neurons=2, number_of_inputs=2)
        output_layer = Layer(number_of_neurons=1, number_of_inputs=2)
        network = Network(layers=[hidden_layer, output_layer])

        inputs = [1.0, 0.5]

        outputs = network.forward(inputs)

        self.assertEqual(len(outputs), 1)
        self.assertGreaterEqual(outputs[0], 0.0)
        self.assertLessEqual(outputs[0], 1.0)


if __name__ == '__main__':
    unittest.main()
