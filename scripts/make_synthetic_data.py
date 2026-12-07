"""Örnek (sentetik) DNS verisi üretir.

Gerçek veri setini (CIC-Bell-DNS-EXF-2021) indirmeden önce modeli
deneyebilmen için normal ve tünel/sızdırma sorguları üretir.

Çalıştır:  python scripts/make_synthetic_data.py
Çıktı:     data/processed/synthetic.csv  (sütunlar: domain, label)
"""

import base64
import csv
import os
import random
import string

random.seed(42)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "data", "processed", "synthetic.csv")

# --- Normal trafik için popüler alan adları ve alt alanlar ---
NORMAL_BASES = [
    "google.com", "youtube.com", "facebook.com", "instagram.com", "twitter.com",
    "wikipedia.org", "amazon.com", "netflix.com", "microsoft.com", "apple.com",
    "github.com", "stackoverflow.com", "reddit.com", "linkedin.com", "spotify.com",
    "whatsapp.com", "zoom.us", "dropbox.com", "cloudflare.com", "office.com",
    "bing.com", "yahoo.com", "ebay.com", "paypal.com", "adobe.com",
    "trendyol.com", "hepsiburada.com", "sahibinden.com", "milliyet.com.tr",
    "hurriyet.com.tr", "n11.com", "getir.com", "yemeksepeti.com",
]
NORMAL_SUBS = ["www", "mail", "api", "cdn", "static", "login", "m", "app",
               "img", "video", "docs", "drive", "maps", "news", "shop", "", ""]

# --- Tünel/sızdırma için sahte saldırgan alan adları ---
EVIL_BASES = [f"{random.choice(string.ascii_lowercase)}{i}x.{suf}"
              for i in range(40)
              for suf in ("com", "net", "org", "info")][:60]


def make_normal():
    base = random.choice(NORMAL_BASES)
    sub = random.choice(NORMAL_SUBS)
    return f"{sub}.{base}" if sub else base


def make_tunnel():
    """Rastgele veriyi base32/hex ile kodlayıp sahte domaine gömer."""
    n = random.randint(20, 70)
    raw = bytes(random.getrandbits(8) for _ in range(n))
    if random.random() < 0.5:
        enc = base64.b32encode(raw).decode().lower().rstrip("=")
    else:
        enc = raw.hex()
    # Uzun kodu 30'ar karakterlik DNS etiketlerine böl (etiket sınırı 63)
    labels = [enc[i:i + 30] for i in range(0, len(enc), 30)]
    return ".".join(labels) + "." + random.choice(EVIL_BASES)


def main(n_each=5000):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    rows = [(make_normal(), 0) for _ in range(n_each)]
    rows += [(make_tunnel(), 1) for _ in range(n_each)]
    random.shuffle(rows)

    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["domain", "label"])
        w.writerows(rows)

    print(f"{len(rows)} satir yazildi -> {os.path.normpath(OUT)}")
    print("Ornek normal :", rows[0] if rows[0][1] == 0 else rows[1])
    print("Ornek tunnel :", next(r for r in rows if r[1] == 1))


if __name__ == "__main__":
    main()
