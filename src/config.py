"""Projenin ortak ayarları. Diğer bütün dosyalar buradan okur."""

# Modelin tanıyacağı karakterler. DNS adlarında sadece bunlar bulunur.
CHARS = "abcdefghijklmnopqrstuvwxyz0123456789-._"

# Özel indeksler:
PAD_IDX = 0   # kısa adların boş kalan kısmını doldurmak için
UNK_IDX = 1   # listede olmayan (bilinmeyen) bir karakter gelirse

# Her karakteri bir sayıya eşleyen sözlük. 0 ve 1 dolu olduğu için +2'den başlıyoruz.
CHAR2IDX = {c: i + 2 for i, c in enumerate(CHARS)}

# Embedding katmanının tanıması gereken toplam sembol sayısı.
VOCAB_SIZE = len(CHARS) + 2

# Her alan adını bu uzunluğa getiriyoruz. Uzunsa kesilir, kısaysa 0 ile doldurulur.
# DNS adları 253 karaktere kadar çıkabilir ama çoğu çok daha kısadır.
# 128 hem tünel adlarını yakalamaya yeter hem de eğitimi hızlandırır.
MAX_LEN = 128
