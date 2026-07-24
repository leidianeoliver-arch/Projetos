# Classificador de Sentimentos em Português

Projeto introdutório de Inteligência Artificial que classifica frases em português
como **positivas** ou **negativas**. O modelo utiliza o algoritmo Naive Bayes
Multinomial e foi implementado somente com a biblioteca padrão do Python.

## Objetivo

Demonstrar, de forma simples e didática, algumas etapas comuns de um projeto de
Processamento de Linguagem Natural:

1. preparação e normalização de textos;
2. treinamento de um modelo probabilístico;
3. classificação de novas frases;
4. exibição da confiança estimada para cada resultado.

## Como executar

É necessário ter Python 3.10 ou superior instalado.

```bash
python sentiment_analysis.py
```

O programa executa alguns exemplos e, em seguida, permite digitar novas frases.
Para encerrar, pressione `Enter` sem informar texto.

## Como executar os testes

```bash
python -m unittest -v
```

## Estrutura

```text
.
├── README.md
├── sentiment_analysis.py
└── test_sentiment_analysis.py
```

## Possíveis melhorias

- ampliar e balancear a base de treinamento;
- separar os dados em conjuntos de treino e teste;
- tratar negações e expressões compostas;
- comparar o resultado com outros algoritmos;
- disponibilizar o modelo por meio de uma interface web.

## Aprendizados

O projeto mostra como a qualidade e a diversidade dos dados influenciam as
previsões de um modelo. Também evidencia que probabilidades ajudam a interpretar
o resultado, mas não eliminam limitações, vieses ou erros de classificação.
