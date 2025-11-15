import unittest
from loss import mean_squared_error


class TestLoss(unittest.TestCase):
    def test_mean_squared_error_with_single_sample(self):
        predictions = [0.8]
        targets = [1.0]

        loss = mean_squared_error(predictions, targets)

        expected_loss = (1.0 - 0.8) ** 2
        self.assertAlmostEqual(loss, expected_loss)

    def test_mean_squared_error_with_multiple_samples(self):
        predictions = [0.8, 0.6, 0.9]
        targets = [1.0, 0.5, 1.0]

        loss = mean_squared_error(predictions, targets)

        expected_loss = ((1.0 - 0.8) ** 2 + (0.5 - 0.6) ** 2 + (1.0 - 0.9) ** 2) / 3.0
        self.assertAlmostEqual(loss, expected_loss)


if __name__ == '__main__':
    unittest.main()
