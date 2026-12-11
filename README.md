# Sentiment Analysis on the IMDB Dataset

A comparative evaluation of three text-representation techniques (**TF-IDF**, **Word2Vec**, and **DistilBERT embeddings**) for binary sentiment classification of IMDB movie reviews. A single Logistic Regression classifier is used across all experiments so that performance differences reflect the quality of the feature representations.

## Overview

This project examines how classical and modern NLP techniques perform on sentiment analysis:

| Representation | Type | Description |
|---|---|---|
| **TF-IDF** | Statistical | Sparse vectors based on term frequency and inverse document frequency |
| **Word2Vec** | Static embeddings | Dense word vectors capturing semantic similarity |
| **DistilBERT** | Contextual embeddings | Transformer-based representations from the last hidden state |

Each representation is used to train a Logistic Regression classifier, and the models are compared using standard classification metrics.

## Methodology

### 1. Data
The IMDB movie reviews dataset is loaded through the Hugging Face `datasets` library and comes with predefined train and test splits.

```python
from datasets import load_dataset
dataset = load_dataset("imdb")
```

### 2. Preprocessing
- Lowercasing
- HTML tag removal
- Removal of punctuation and numbers
- Tokenization with NLTK
- Stopword removal

### 3. Feature Extraction
- **TF-IDF:** documents are converted into weighted term vectors.
- **Word2Vec:** a model is trained on the tokenized corpus, and each document is represented as the average of its word vectors.
- **DistilBERT:** contextual embeddings are extracted from the last hidden state.

### 4. Classification
A Logistic Regression classifier is trained on each feature representation.

### 5. Evaluation
Models are evaluated using accuracy, precision, recall, and F1-score on the held-out test set.

## Results

![Model Comparison](./Comparison.png)

## Tech Stack

Python, PyTorch, Hugging Face Transformers, Hugging Face Datasets, scikit-learn, NLTK, Gensim, BeautifulSoup

## Getting Started

```bash
git clone https://github.com/itishacodes/sentiment-analysis.git
cd sentiment-analysis
jupyter notebook IMDB.ipynb
```
