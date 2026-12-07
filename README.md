# DNS Tünelleme ve Veri Sızdırma Tespiti (CNN)

DNS sorgularını analiz ederek **tünelleme / veri sızdırma** saldırılarını tespit eden,
karakter seviyesinde bir Evrişimli Sinir Ağı (CharCNN) projesi.

Model, alan adını (ör. `MZXW6YTB...evil.com`) harf harf okur ve normal mi yoksa
tünel trafiği mi olduğuna karar verir. Elle özellik çıkarmaya gerek kalmadan
şüpheli desenleri (uzun, rastgele, rakam yoğun alt alan adları) kendisi öğrenir.

## Proje yapısı

```
dns-tunnel-cnn/
├── src/
│   ├── config.py       # Ortak ayarlar (karakter seti, uzunluk)
│   ├── dataset.py      # Alan adı -> sayı dizisi + PyTorch Dataset
│   ├── model.py        # CharCNN modeli
│   ├── preprocess.py   # Veri okuma, domain bazında bölme, pcap->csv
│   ├── features.py     # Baseline: elle özellik + Random Forest
│   ├── metrics.py      # Accuracy, Precision, Recall, F1, ROC-AUC
│   ├── train.py        # Eğitim döngüsü
│   └── evaluate.py     # Test + karmaşıklık matrisi
├── scripts/
│   └── make_synthetic_data.py   # Örnek veri üretici
├── data/               # Veri (git'e dahil değil)
├── models/             # Eğitilmiş modeller (git'e dahil değil)
├── reports/            # Grafikler (git'e dahil değil)
├── check_gpu.py        # GPU kontrolü
└── requirements.txt
```

## Kurulum

### 1. Sanal ortamı oluştur (Python 3.12)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

> PowerShell "script çalıştırılamıyor" hatası verirse:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` komutunu bir kez çalıştır.

### 2. PyTorch'u GPU destekli kur

Bu makinede **NVIDIA RTX 5070 (Blackwell)** var. GPU için CUDA'lı sürüm şart:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

### 3. Diğer kütüphaneler

```powershell
pip install -r requirements.txt
```

### 4. GPU'yu doğrula

```powershell
python check_gpu.py
```

`CUDA var mi? : True` görmelisin.

## Kullanım

### 1. Örnek veri üret (gerçek veri setini indirmeden denemek için)

```powershell
python scripts/make_synthetic_data.py
```

### 2. Modeli eğit

```powershell
python src/train.py --data data/processed/synthetic.csv --epochs 15
```

### 3. Değerlendir (metrikler + karmaşıklık matrisi)

```powershell
python src/evaluate.py --data data/processed/synthetic.csv
```

### 4. Karşılaştırma modeli (Random Forest baseline)

```powershell
python src/features.py data/processed/synthetic.csv
```

## Gerçek veri seti

Sentetik veri sadece hızlı deneme içindir. Asıl sonuçlar için:

- **CIC-Bell-DNS-EXF-2021** — Canadian Institute for Cybersecurity.
  İndirip `data/raw/` altına koy. PCAP ise `src/preprocess.py` içindeki
  `pcap_to_df()` ile CSV'ye çevir (sütunlar: `domain`, `label`).

## Yöntem notları

- **Domain bazında bölme:** Aynı alan adına ait sorgular hep aynı parçaya gider.
  Bu, modelin alan adını ezberleyip sahte başarı elde etmesini (veri sızıntısını) önler.
- **Sınıf dengesizliği:** `BCEWithLogitsLoss` içinde `pos_weight` ile ele alınır.
- **Baseline karşılaştırması:** CNN'in avantajını göstermek için elle özellik
  çıkaran bir Random Forest ile kıyaslanır.
