import unittest

from sentiment_analysis import (
    NaiveBayesSentimentClassifier,
    create_trained_classifier,
    tokenize,
)


class TokenizeTests(unittest.TestCase):
    def test_normalizes_case_and_accents(self) -> None:
        self.assertEqual(tokenize("ÓTIMA solução!"), ["otima", "solucao"])


class ClassifierTests(unittest.TestCase):
    def setUp(self) -> None:
        self.classifier = create_trained_classifier()

    def test_classifies_positive_sentence(self) -> None:
        prediction = self.classifier.predict("excelente solução, gostei bastante")
        self.assertEqual(prediction.label, "positivo")
        self.assertGreater(prediction.confidence, 0.5)

    def test_classifies_negative_sentence(self) -> None:
        prediction = self.classifier.predict("experiência ruim, lenta e frustrante")
        self.assertEqual(prediction.label, "negativo")
        self.assertGreater(prediction.confidence, 0.5)

    def test_probabilities_sum_to_one(self) -> None:
        prediction = self.classifier.predict("resultado do sistema")
        self.assertAlmostEqual(sum(prediction.probabilities.values()), 1.0)

    def test_requires_training(self) -> None:
        classifier = NaiveBayesSentimentClassifier()
        with self.assertRaises(RuntimeError):
            classifier.predict("teste")

    def test_rejects_empty_training_data(self) -> None:
        classifier = NaiveBayesSentimentClassifier()
        with self.assertRaises(ValueError):
            classifier.train([])


if __name__ == "__main__":
    unittest.main()
