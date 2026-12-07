"""CIC-Bell-DNS-EXF-2021 PCAP dosyalarini domain,label tablosuna cevirir.

CIC'in hazir CSV'si ham alan adini icermez (sadece 30 sayisal ozellik).
Karakter seviyeli CNN'imiz icin alan adi metni lazim, o da PCAP'lerde.
Bu script PCAP'lerden DNS sorgu adlarini cikarip etiketler.

NOT: CIC'in exfil araci (iodine turevi) standart-disi DNS sorgulari uretir;
scapy'nin DNS cozucusu bunlari cozemez. Bu yuzden qname'i ham bayttan
HOSGORULU bir cozucuyle cikariyoruz (bkz. _lenient_qname). Sadece UDP/53
sorgulari (qr=0) alinir; yerel mDNS gurultusu (port 5353) haric tutulur.

ETIKETLEME (dosya YOLUNA gore):
    yolunda 'benign' gecen pcap  -> label 0 (normal)
    yolunda 'attack'/'exf'/'malicious' gecen pcap -> label 1 (tunnel)

Onerilen klasor duzeni:
    data/raw/benign/...pcap
    data/raw/attack/...pcap

Calistir (proje kokunden):
    python src/prepare_cic.py --raw data/raw --out data/processed/cic.csv
Sonra:
    python src/train.py --data data/processed/cic.csv --epochs 15
"""

import argparse
import csv
import os
import sys

BENIGN_KEYS = ("benign", "normal", "legit")
ATTACK_KEYS = ("attack", "exf", "malicious", "tunnel")


def label_for_path(path: str):
    """Dosya yoluna bakarak etiketi belirler. Belirsizse None doner."""
    low = path.lower()
    if any(k in low for k in BENIGN_KEYS):
        return 0
    if any(k in low for k in ATTACK_KEYS):
        return 1
    return None


def category_for_path(path: str) -> str:
    low = path.lower()
    heavy = "heavy" in low
    light = "light" in low
    if heavy and not light:
        return "heavy"
    if light and not heavy:
        return "light"
    return "unknown"


def find_pcaps(raw_dir: str):
    """raw_dir altinda tum .pcap / .pcapng dosyalarini bulur."""
    out = []
    for root, _dirs, files in os.walk(raw_dir):
        for f in files:
            if f.lower().endswith((".pcap", ".pcapng", ".cap")):
                out.append(os.path.join(root, f))
    return sorted(out)


def _lenient_qname(msg: bytes):
    """DNS mesajindan (qr, qname, qtype) cozer; sorgu degilse None.

    Standart etiket yapisina uymayan tunel sorgularinda da calisir:
    gecersiz uzunluk baytini ayrac kabul eder, okunabilir karakterleri toplar.
    """
    if len(msg) < 13:
        return None
    qr = (msg[2] >> 7) & 1
    qd = int.from_bytes(msg[4:6], "big")
    if qd < 1:
        return None
    pos = 12
    parts = []
    clean = False
    for _ in range(255):
        if pos >= len(msg):
            break
        length = msg[pos]
        if length == 0:
            clean = True
            pos += 1
            break
        if length & 0xC0:        # sikistirma isaretcisi -> dur
            break
        pos += 1
        parts.append(msg[pos:pos + length].decode("latin1", "replace"))
        pos += length
    qtype = 0
    if clean and pos + 2 <= len(msg):
        qtype = int.from_bytes(msg[pos:pos + 2], "big")
    name = ".".join(parts)
    name = "".join(c for c in name if 32 <= ord(c) < 127).rstrip(".")
    return qr, name, qtype


def extract_queries(pcap_path: str):
    """PCAP'ten DNS SORGULARINI (UDP/53, qr=0) streaming + hosgorulu cikarir.

    Her oge: (time, domain, qtype)
    """
    from scapy.all import PcapReader, UDP

    with PcapReader(pcap_path) as reader:
        for pkt in reader:
            try:
                if not pkt.haslayer(UDP):
                    continue
                udp = pkt[UDP]
                if udp.dport != 53 and udp.sport != 53:
                    continue
                res = _lenient_qname(bytes(udp.payload))
                if res is None:
                    continue
                qr, name, qtype = res
                if qr == 0 and name:
                    yield float(pkt.time), name, qtype
            except Exception:
                continue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw", help="PCAP'lerin bulundugu klasor")
    ap.add_argument("--out", default="data/processed/cic.csv")
    ap.add_argument("--dedup", action="store_true",
                    help="Ayni (domain,label) ciftini tekrar yazma")
    args = ap.parse_args()

    pcaps = find_pcaps(args.raw)
    if not pcaps:
        print(f"'{args.raw}' altinda PCAP bulunamadi.")
        print("Once CIC veri setini indirip buraya yerlestir:")
        print("  data/raw/benign/...pcap   ve   data/raw/attack/...pcap")
        sys.exit(1)

    print(f"{len(pcaps)} PCAP dosyasi bulundu.\n")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    seen = set()
    counts = {0: 0, 1: 0}
    skipped = []

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["domain", "label", "qtype", "category"])

        for path in pcaps:
            label = label_for_path(path)
            if label is None:
                skipped.append(path)
                print(f"  ATLANDI (etiket belirsiz): {os.path.basename(path)}")
                continue
            cat = category_for_path(path)
            name_tag = "benign" if label == 0 else "attack"
            n = 0
            for _time, domain, qtype in extract_queries(path):
                if args.dedup:
                    key = (domain, label)
                    if key in seen:
                        continue
                    seen.add(key)
                w.writerow([domain, label, qtype, cat])
                counts[label] += 1
                n += 1
            print(f"  {name_tag:6s} [{cat:7s}] {os.path.basename(path)} -> {n} sorgu")

    total = counts[0] + counts[1]
    print(f"\nTamam -> {os.path.normpath(args.out)}")
    print(f"  Normal (0): {counts[0]}")
    print(f"  Tunnel (1): {counts[1]}")
    print(f"  Toplam    : {total}")
    if total:
        print(f"  Tunnel orani: {counts[1] / total:.1%}")
    if skipped:
        print(f"\n{len(skipped)} dosya etiketlenemedi (yolunda benign/attack gecmiyor).")
        print("Bunlari data/raw/benign/ veya data/raw/attack/ altina tasi.")


if __name__ == "__main__":
    main()
