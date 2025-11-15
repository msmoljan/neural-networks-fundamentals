import unittest
from src.neuron import Neuron


class TestNeuron(unittest.TestCase):
    def test_forward_pass_computes_weighted_sum(self):
        weights = [0.5, 0.3]
        bias = 0.1
        neuron = Neuron(weights, bias)

        inputs = [1.0, 2.0]

        output = neuron.forward(inputs)

        expected_output = 1.0 * 0.5 + 2.0 * 0.3 + 0.1
        self.assertAlmostEqual(output, expected_output)


if __name__ == '__main__':
    unittest.main()
