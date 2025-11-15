import unittest
from layer import Layer


class TestLayer(unittest.TestCase):
    def test_forward_pass_with_two_neurons(self):
        number_of_neurons = 2
        number_of_inputs = 2
        layer = Layer(number_of_neurons, number_of_inputs)

        inputs = [1.0, 0.5]

        outputs = layer.forward(inputs, activation=True)

        self.assertEqual(len(outputs), 2)
        for output in outputs:
            self.assertGreaterEqual(output, 0.0)
            self.assertLessEqual(output, 1.0)


if __name__ == '__main__':
    unittest.main()
