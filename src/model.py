"""Karakter seviyesinde CNN modeli (PyTorch)."""

import torch
import torch.nn as nn

from config import VOCAB_SIZE, PAD_IDX


class CharCNN(nn.Module):
    """Alan adını harf harf okuyup 'tünel mi değil mi' kararını veren ağ.

    Mantık (büyüteç benzetmesi):
      1. Embedding: her harfe anlam vektörü verir.
      2. Conv1d'ler: 3, 4 ve 5 harflik büyüteçlerle desen arar.
      3. MaxPool:  her büyütecin gördüğü en güçlü deseni alır.
      4. Dense:    bulguları toplayıp tek bir karara indirger.
    """

    def __init__(self, vocab_size=VOCAB_SIZE, embed_dim=32,
                 num_filters=128, kernel_sizes=(3, 4, 5), dropout=0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        # Her kernel boyutu için ayrı bir evrişim kolu
        self.convs = nn.ModuleList(
            [nn.Conv1d(embed_dim, num_filters, k) for k in kernel_sizes]
        )
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(num_filters * len(kernel_sizes), 64)
        self.fc2 = nn.Linear(64, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        # x: (batch, seq_len)  -> sayı dizileri
        emb = self.embedding(x)            # (batch, seq, embed)
        emb = emb.transpose(1, 2)          # (batch, embed, seq) -- Conv1d bunu ister
        feats = []
        for conv in self.convs:
            c = self.relu(conv(emb))       # (batch, filters, L)
            pooled = torch.max(c, dim=2).values   # global max pool -> (batch, filters)
            feats.append(pooled)
        x = torch.cat(feats, dim=1)        # tüm kolları birleştir
        x = self.dropout(x)
        x = self.relu(self.fc1(x))
        logit = self.fc2(x)                # (batch, 1) -- ham skor (sigmoid'siz)
        return logit.squeeze(1)            # (batch,)
