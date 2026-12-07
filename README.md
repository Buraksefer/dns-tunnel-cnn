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

## Gerçek veri seti (CIC-Bell-DNS-EXF-2021)

Sentetik veri sadece hızlı deneme içindir. Asıl sonuçlar için CIC veri setini kullan.

> **Önemli:** CIC'in hazır CSV dosyaları sadece 30 sayısal özellik içerir, ham
> alan adını (qname) İÇERMEZ. Karakter seviyeli CNN'imiz ham alan adına ihtiyaç
> duyduğu için **PCAP** dosyalarını kullanıyoruz.

### 1. İndir

- Sayfa: https://www.unb.ca/cic/datasets/dns-exf-2021.html
- "Download the dataset" → açılan **formu kendi bilgilerinle doldur** (Ad, Soyad,
  E-posta, Kurum, Ülke). İndirme linki forma gönderilir.

### 2. Yerleştir

Sunucudaki yapı: `PCAP/` altında `Attack_heavy_Benign/` ve `Attack_Light_Benign/`
klasörleri var; her birinin içinde `Attacks.zip` (saldırı) ve `Benign.zip` (normal)
bulunur. Ayrıca en üst seviyede bir `Benign.zip` daha vardır.

Zip'leri şöyle çıkar (etiket, hangi klasöre koyduğuna göre belirlenir):

```
data/raw/
├── benign/              ← en üstteki Benign.zip buraya çıkar   (label 0)
└── attack/
    ├── heavy/           ← Attack_heavy_Benign/Attacks.zip      (label 1)
    └── light/           ← Attack_Light_Benign/Attacks.zip      (label 1)
```

- Her zip tek bir sınıftır, o yüzden etiketler temizdir.
- `heavy` / `light` alt klasör adları `category` sütununa yazılır (EDA için faydalı).
- İstersen senaryoların içindeki `Benign.zip` dosyalarını da `data/raw/benign/`
  altına ayrı alt klasörlerle ekleyip normal örnek sayısını artırabilirsin.

### 3. PCAP → CSV'ye çevir

```powershell
python src\prepare_cic.py --raw data\raw --out data\processed\cic.csv
```

### 4. Eğit ve değerlendir (sentetikle aynı komutlar)

```powershell
python src\train.py --data data\processed\cic.csv --epochs 15
python src\evaluate.py --data data\processed\cic.csv
python src\features.py data\processed\cic.csv
```

> **Etiketleme notu (rapora yaz):** Saldırı PCAP'leri çoğunlukla exfil trafiği
> içerir ama arada normal arka plan sorguları da olabilir. Dosya bazında
> etiketlediğimiz için bu küçük bir gürültü kaynağıdır. Daha temiz etiket için
> CIC'in zaman damgası çizelgesi ya da exfil domaini filtresi kullanılabilir.

## Yöntem notları

- **Domain bazında bölme:** Aynı alan adına ait sorgular hep aynı parçaya gider.
  Bu, modelin alan adını ezberleyip sahte başarı elde etmesini (veri sızıntısını) önler.
- **Sınıf dengesizliği:** `BCEWithLogitsLoss` içinde `pos_weight` ile ele alınır.
- **Baseline karşılaştırması:** CNN'in avantajını göstermek için elle özellik
  çıkaran bir Random Forest ile kıyaslanır.
