"""PyTorch GRU architecture and tokenization helpers."""

from __future__ import annotations

import re
from collections import Counter

import torch
from torch import nn

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[+#.-][a-z0-9]+)*", str(text).lower())


def build_vocabulary(
    texts: list[str], max_vocab_size: int = 20_000, min_frequency: int = 2
) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for text in texts:
        counts.update(tokenize(text))
    vocabulary = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for word, count in counts.most_common(max_vocab_size - 2):
        if count < min_frequency:
            break
        vocabulary[word] = len(vocabulary)
    return vocabulary


def encode_text(text: str, vocabulary: dict[str, int], max_length: int) -> list[int]:
    unknown = vocabulary[UNK_TOKEN]
    encoded = [vocabulary.get(token, unknown) for token in tokenize(text)[:max_length]]
    encoded += [vocabulary[PAD_TOKEN]] * (max_length - len(encoded))
    return encoded


class GRUClassifier(nn.Module):
    def __init__(
        self,
        vocabulary_size: int,
        number_of_classes: int,
        embedding_dimension: int = 96,
        hidden_dimension: int = 128,
        dropout: float = 0.35,
        padding_index: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(
            vocabulary_size, embedding_dimension, padding_idx=padding_index
        )
        self.gru = nn.GRU(
            embedding_dimension,
            hidden_dimension,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_dimension * 2, number_of_classes)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(token_ids)
        _, hidden = self.gru(embedded)
        representation = torch.cat((hidden[-2], hidden[-1]), dim=1)
        return self.output(self.dropout(representation))

