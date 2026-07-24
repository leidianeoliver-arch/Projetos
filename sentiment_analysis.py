"""Classificador didático de sentimentos em português.

O módulo implementa um modelo Naive Bayes Multinomial sem dependências externas.
Ele é adequado para fins educacionais e não deve ser tratado como um sistema de
decisão para situações críticas.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass


TRAINING_DATA = [
    ("adorei o resultado e o atendimento foi excelente", "positivo"),
    ("o projeto ficou ótimo e superou minhas expectativas", "positivo"),
    ("estou feliz com a solução apresentada", "positivo"),
    ("a experiência foi muito boa e eficiente", "positivo"),
    ("o sistema é rápido simples e confiável", "positivo"),
    ("parabéns pelo trabalho excelente", "positivo"),
    ("gostei bastante da nova funcionalidade", "positivo"),
    ("a equipe resolveu o problema com competência", "positivo"),
    ("o resultado foi ruim e decepcionante", "negativo"),
    ("não gostei do atendimento recebido", "negativo"),
    ("o sistema é lento confuso e instável", "negativo"),
    ("a experiência foi péssima e frustrante", "negativo"),
    ("o projeto apresentou muitos erros", "negativo"),
    ("estou insatisfeito com a solução", "negativo"),
    ("o serviço falhou novamente", "negativo"),
    ("a entrega atrasou e causou problemas", "negativo"),
]


def tokenize(text: str) -> list[str]:
    """Normaliza o texto e retorna palavras com dois ou mais caracteres."""
    normalized = unicodedata.normalize("NFKD", text.lower())
    without_accents = "".join(
        char for char in normalized if not unicodedata.combining(char)
    )
    return re.findall(r"[a-z0-9]{2,}", without_accents)


@dataclass(frozen=True)
class Prediction:
    """Resultado de uma classificação."""

    label: str
    confidence: float
    probabilities: dict[str, float]


class NaiveBayesSentimentClassifier:
    """Classificador Naive Bayes Multinomial para textos curtos."""

    def __init__(self) -> None:
        self._word_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self._document_counts: Counter[str] = Counter()
        self._total_words: Counter[str] = Counter()
        self._vocabulary: set[str] = set()
        self._trained = False

    def train(self, samples: list[tuple[str, str]]) -> None:
        """Treina o modelo com pares no formato (texto, classe)."""
        if not samples:
            raise ValueError("A base de treinamento não pode estar vazia.")

        self._word_counts.clear()
        self._document_counts.clear()
        self._total_words.clear()
        self._vocabulary.clear()

        for text, label in samples:
            if not label.strip():
                raise ValueError("Todas as amostras precisam de uma classe.")

            words = tokenize(text)
            self._document_counts[label] += 1
            self._word_counts[label].update(words)
            self._total_words[label] += len(words)
            self._vocabulary.update(words)

        self._trained = True

    def predict(self, text: str) -> Prediction:
        """Classifica um texto e retorna classe, confiança e probabilidades."""
        if not self._trained:
            raise RuntimeError("O modelo precisa ser treinado antes da previsão.")

        words = tokenize(text)
        total_documents = sum(self._document_counts.values())
        vocabulary_size = max(len(self._vocabulary), 1)
        log_scores: dict[str, float] = {}

        for label, document_count in self._document_counts.items():
            log_probability = math.log(document_count / total_documents)
            denominator = self._total_words[label] + vocabulary_size

            for word in words:
                word_frequency = self._word_counts[label][word]
                log_probability += math.log((word_frequency + 1) / denominator)

            log_scores[label] = log_probability

        highest_log_score = max(log_scores.values())
        unnormalized = {
            label: math.exp(score - highest_log_score)
            for label, score in log_scores.items()
        }
        total_score = sum(unnormalized.values())
        probabilities = {
            label: score / total_score for label, score in unnormalized.items()
        }
        best_label = max(probabilities, key=probabilities.get)

        return Prediction(
            label=best_label,
            confidence=probabilities[best_label],
            probabilities=probabilities,
        )


def create_trained_classifier() -> NaiveBayesSentimentClassifier:
    """Cria e devolve o classificador treinado com a base de exemplo."""
    classifier = NaiveBayesSentimentClassifier()
    classifier.train(TRAINING_DATA)
    return classifier


def format_prediction(text: str, prediction: Prediction) -> str:
    """Formata um resultado para exibição no terminal."""
    return (
        f'Frase: "{text}"\n'
        f"Sentimento: {prediction.label}\n"
        f"Confiança estimada: {prediction.confidence:.1%}"
    )


def main() -> None:
    """Executa exemplos e inicia o modo interativo."""
    classifier = create_trained_classifier()
    examples = [
        "A solução ficou excelente e muito rápida",
        "O sistema apresentou erros e foi frustrante",
    ]

    print("Classificador de Sentimentos em Português")
    print("=" * 44)
    for example in examples:
        print(format_prediction(example, classifier.predict(example)))
        print("-" * 44)

    print("Digite uma frase para analisar ou pressione Enter para sair.")
    while True:
        text = input("> ").strip()
        if not text:
            break
        print(format_prediction(text, classifier.predict(text)))


if __name__ == "__main__":
    main()

