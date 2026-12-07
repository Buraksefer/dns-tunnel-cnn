"""Ham veriyi okuma, temizleme ve bölme işlemleri."""

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def extract_reg_domain(domain: str) -> str:
    """Kayıtlı alan adını (son iki etiket) çıkarır.

    "a.b.evil.com" -> "evil.com"
    Not: .co.uk gibi özel durumlar için kabadır. Daha hassası için
    'tldextract' kütüphanesi kullanılabilir.
    """
    parts = str(domain).strip().rstrip(".").split(".")
    return ".".join(parts[-2:]) if len(parts) >= 2 else domain


def add_reg_domain(df: pd.DataFrame) -> pd.DataFrame:
    if "reg_domain" not in df.columns:
        df = df.copy()
        df["reg_domain"] = df["domain"].map(extract_reg_domain)
    return df


def make_splits(df: pd.DataFrame, seed: int = 42):
    """Veriyi %70 eğitim / %15 doğrulama / %15 test olarak böler.

    ÖNEMLİ: Bölme DOMAIN BAZINDA yapılır. Aynı kayıtlı alan adına ait
    sorgular hep aynı parçaya gider. Böylece model alan adını ezberleyip
    sahte başarı elde edemez (veri sızıntısını önler).
    """
    df = add_reg_domain(df)
    groups = df["reg_domain"].values

    # Önce eğitim (%70) ile geçici (%30) ayır
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, temp_idx = next(gss1.split(df, groups=groups))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    temp_df = df.iloc[temp_idx].reset_index(drop=True)

    # Geçici kısmı ikiye böl -> doğrulama (%15) ve test (%15)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    val_idx, test_idx = next(gss2.split(temp_df, groups=temp_df["reg_domain"].values))
    val_df = temp_df.iloc[val_idx].reset_index(drop=True)
    test_df = temp_df.iloc[test_idx].reset_index(drop=True)

    return train_df, val_df, test_df


def pcap_to_df(pcap_path: str) -> pd.DataFrame:
    """Bir .pcap dosyasından DNS SORGULARINI çıkarıp tabloya çevirir.

    scapy gerekir:  pip install scapy
    Çıktı sütunları: time, domain, qtype
    """
    from scapy.all import rdpcap, DNS, DNSQR

    packets = rdpcap(pcap_path)
    rows = []
    for p in packets:
        # qr == 0 -> sorgu (soru), qr == 1 -> cevap
        if p.haslayer(DNSQR) and p.haslayer(DNS) and p[DNS].qr == 0:
            rows.append({
                "time": float(p.time),
                "domain": p[DNSQR].qname.decode(errors="ignore").rstrip("."),
                "qtype": int(p[DNSQR].qtype),
            })
    return pd.DataFrame(rows)
