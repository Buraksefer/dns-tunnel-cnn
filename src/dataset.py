"""Alan adlarını modele verilebilecek sayı dizilerine çevirir."""

import torch
from torch.utils.data import Dataset

from config import CHAR2IDX, UNK_IDX, PAD_IDX, MAX_LEN


def encode(domain: str):
    """Bir alan adını sabit uzunlukta bir sayı listesine çevirir.

    Örnek: "abc.com" -> [2, 3, 4, 39, 4, 16, 14, 0, 0, ...]
    Sondaki 0'lar padding (boşluk doldurma).
    """
    domain = str(domain).lower().strip().rstrip(".")[:MAX_LEN]
    idxs = [CHAR2IDX.get(c, UNK_IDX) for c in domain]
    idxs += [PAD_IDX] * (MAX_LEN - len(idxs))   # eksik kalanı 0 ile doldur
    return idxs


class DNSDataset(Dataset):
    """PyTorch'un eğitim sırasında veriyi okumak için kullandığı sarmalayıcı."""

    def __init__(self, domains, labels):
        self.x = torch.tensor([encode(d) for d in domains], dtype=torch.long)
        self.y = torch.tensor(list(labels), dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]
