# DNS Tünelleme ve Veri Sızdırma Tespiti: Karakter Seviyeli Evrişimli Sinir Ağı (CharCNN)

**Öğrenci:** Burak Sefer &nbsp;·&nbsp; **Numara:** 234410164
**Konu:** DNS tünelleme ve veri sızdırma tespiti &nbsp;·&nbsp; **Model:** CNN &nbsp;·&nbsp; **Veri:** DNS sorgu verisi
**Tarih:** Aralık 2026

> Not: Başlıktaki ad ve numara ödev listesinden alınmıştır; göndermeden önce doğruluğunu kontrol et.

---

## Özet

Bu çalışmada, DNS sorgu adlarını analiz ederek DNS tünelleme ve veri sızdırma (exfiltration)
saldırılarını tespit eden, karakter seviyesinde bir Evrişimli Sinir Ağı (CharCNN) geliştirilmiştir.
Model, alan adını harf harf okuyarak şüpheli örüntüleri (uzun, yüksek entropili, kodlanmış alt
alan adları) **elle özellik çıkarmaya gerek kalmadan** öğrenir. Gerçek dünya verisi olarak
**CIC-Bell-DNS-EXF-2021** veri setinin ham PCAP kayıtları kullanılmış, bunlardan 336.487 DNS
sorgusu çıkarılmıştır. Model, test kümesinde **%99,90 doğruluk** ve **0,9994 F1** skoru elde
etmiştir. Karşılaştırma amacıyla kurulan, elle çıkarılmış özelliklere dayalı bir Random Forest
modeliyle benzer başarı elde edilmiş; bu da tünelleme trafiğinin ayırt edilebilirliğini ve
CharCNN'in özellik mühendisliği olmadan aynı başarıya ulaşabildiğini göstermiştir.

---

## 1. Giriş

### 1.1. DNS ve DNS Tünelleme

Alan Adı Sistemi (DNS), insanların okuyabildiği alan adlarını (`ornek.com`) IP adreslerine
çeviren, internetin temel servislerinden biridir. Güvenlik duvarları neredeyse her zaman DNS
trafiğine (UDP/53) izin verir, çünkü DNS olmadan ağ kullanılamaz hâle gelir. Saldırganlar bu
güveni kötüye kullanır: **DNS tünelleme**, veriyi DNS sorgularının içine gizleyerek güvenlik
kontrollerini aşan gizli bir iletişim kanalı kurma tekniğidir.

**Veri sızdırma (exfiltration)** senaryosunda, kurban makinedeki zararlı yazılım çalmak istediği
veriyi Base32/Base64 gibi bir yöntemle kodlar ve saldırganın sahip olduğu bir alan adının alt
alan adına gömer:

```
Normal sorgu   : mail.google.com
Tünel sorgusu  : MZXW6YTBOI2DAMRQGEZTKNBV.t.saldirgan.com
```

Sorgu, DNS çözümleme zinciri boyunca ilerleyerek saldırganın yetkili ad sunucusuna ulaşır;
saldırgan alt alan adını çözerek veriyi elde eder. Bu kanal çift yönlü komuta-kontrol (C2) için
de kullanılabilir.

### 1.2. Problem Tanımı ve Amaç

Tünel sorguları, normal sorgulardan belirli istatistiksel özelliklerle ayrışır: daha uzun
olmaları, yüksek entropi (rastgelelik), yüksek rakam oranı ve düşük sesli harf oranı. Bu çalışmanın
amacı, bir DNS sorgusunu girdi alıp onu **normal (0)** veya **tünel (1)** olarak sınıflandıran
denetimli bir derin öğrenme modeli geliştirmektir.

### 1.3. Katkı

- Ham alan adını girdi olarak kullanan, karakter seviyesinde bir CNN sınıflandırıcısı.
- CIC-Bell-DNS-EXF-2021 PCAP kayıtlarından, standart-dışı tünel sorgularını da yakalayan
  sağlam bir ön işleme hattı.
- Veri sızıntısını önleyen domain bazlı bölme ve sınıf dengesizliğinin ele alınması.
- Elle özellik çıkaran klasik bir yöntem (Random Forest) ile adil karşılaştırma ve ayrıntılı
  hata analizi.

---

## 2. İlgili Çalışmalar

DNS tünelleme tespiti üç ana yaklaşımda incelenebilir:

1. **Kural/eşik tabanlı yöntemler:** Sorgu uzunluğu, alt alan adı sayısı veya saniyedeki sorgu
   sayısı için eşikler belirlenir. Basittir ama yeni tekniklere ve eşik kaçırmaya karşı kırılgandır.
2. **Klasik makine öğrenmesi:** Alan adından elle özellikler (uzunluk, entropi, rakam oranı vb.)
   çıkarılıp Random Forest, SVM gibi modeller eğitilir. Başarılıdır ama özellik mühendisliği
   uzmanlık ve emek gerektirir.
3. **Derin öğrenme:** Karakter/alt-sözcük seviyesinde CNN veya LSTM mimarileri, ham alan adından
   örüntüleri doğrudan öğrenir ve elle özellik çıkarma ihtiyacını ortadan kaldırır.

Bu çalışmada kullanılan veri seti, Mahdavifar ve ark. (2021) tarafından yayımlanan
CIC-Bell-DNS-EXF-2021'dir; ilgili makalede DNS tabanlı veri sızdırma için hafif bir hibrit tespit
yöntemi önerilmiştir.

---

## 3. Veri Seti ve Ön İşleme

### 3.1. CIC-Bell-DNS-EXF-2021

Kanada Siber Güvenlik Enstitüsü (CIC) tarafından yayımlanan veri seti, normal (benign) ve iki
yoğunlukta (hafif/ağır) veri sızdırma trafiği içerir. Saldırı trafiği, altı farklı dosya türünün
(ses, sıkıştırılmış, çalıştırılabilir, görsel, metin, video) DNS üzerinden sızdırılmasıyla
üretilmiştir. Bu çalışmada, sorgu adının ham metnine erişebilmek için **PCAP** kayıtları
kullanılmıştır (veri setinin hazır CSV dosyaları yalnızca 30 türetilmiş sayısal özellik içerir ve
ham alan adını barındırmaz; karakter seviyeli model için uygun değildir).

### 3.2. PCAP'ten Sorgu Çıkarma

Saldırı kayıtları **iodine** türevi bir tünel aracıyla üretilmiştir. Bu araç, veriyi küçük parçalara
bölüp çok sayıda kısa DNS sorgusuyla gönderir ve sorguların etiket (label) yapısı standart DNS tel
biçimine tam uymaz. Bu nedenle standart ayrıştırıcılar (ör. scapy'nin DNS çözücüsü) bu sorguları
çözemez; yalnızca arka plandaki yerel mDNS gürültüsünü yakalar. Bu sorunu aşmak için UDP/53 üzerindeki
sorgu paketlerinin (qr=0) ham baytlarından, geçersiz uzunluk baytını ayraç kabul eden **hoşgörülü bir
qname çözücü** yazılmıştır. Böylece gerçek exfil sorguları doğru biçimde çıkarılmıştır.

Etiketleme, PCAP dosyasının kategorisine (benign/attack klasörü) göre yapılmıştır.

### 3.3. Sınıf Dağılımı

Çıkarılan toplam sorgu sayısı **336.487**'dir:

| Sınıf | Sorgu sayısı | Oran |
|---|---|---|
| Tünel (1) | 252.447 | %75,0 |
| Normal (0) | 84.040 | %25,0 |

Örnek sorgular:

| Etiket | Örnek | Ort. uzunluk |
|---|---|---|
| Tünel | `20759.YC7XZVk3nQeQ9Q0iO2WC1sII2C--PIZ_ihD` | 40,9 karakter |
| Normal | `undiksha.ac.id`, `uic.edu`, `nginx.com` | 14,0 karakter |

Tünel sorgularının medyan uzunluğu 41, normal sorgularınki 13 karakterdir; bu belirgin ayrım,
problemin öğrenilebilirliğinin ilk işaretidir.

### 3.4. Karakter Kodlama

Her alan adı küçük harfe çevrilip sabit uzunluğa (128 karakter) getirilir; her karakter bir tam
sayıya eşlenir (`a-z`, `0-9`, `-`, `.`, `_`), bilinmeyen karakterler ve boşluk doldurma (padding)
için özel indeksler ayrılır.

### 3.5. Veri Sızıntısını Önleme: Domain Bazlı Bölme

Veri %70 eğitim, %15 doğrulama, %15 test olarak bölünmüştür. Bölme **domain bazında**
(`GroupShuffleSplit`) yapılır: aynı kayıtlı alan adına ait sorgular hep aynı parçaya düşer. Bu,
modelin alan adını ezberleyip yapay yüksek başarı elde etmesini (veri sızıntısını) önler.

Bölme sonucu: eğitim 236.436, doğrulama 50.070, test 49.981 sorgu.

---

## 4. Yöntem

### 4.1. CharCNN Mimarisi

Model, alan adını bir karakter dizisi olarak ele alır ve farklı uzunluktaki örüntüleri paralel
evrişim kollarıyla yakalar:

| Katman | Açıklama |
|---|---|
| Embedding | Her karakteri 32 boyutlu bir vektöre gömer |
| Conv1D × 3 | Çekirdek boyutları 3, 4, 5; her biri 128 filtre, ReLU |
| Global Max Pooling | Her kolun en güçlü aktivasyonunu alır |
| Concatenate + Dropout(0,5) | Kolları birleştirir, aşırı öğrenmeyi azaltır |
| Dense(64) → Dense(1) | Kararı tek bir skora indirger (sigmoid/logit) |

Sezgisel olarak her evrişim kolu, alan adı üzerinde kayan bir "büyüteç" gibi davranır ve
3/4/5 karakterlik örüntüleri arar; model hangi örüntünün tünele işaret ettiğini kendisi öğrenir.

### 4.2. Eğitim Ayarları

| Parametre | Değer |
|---|---|
| Kayıp fonksiyonu | `BCEWithLogitsLoss` (`pos_weight` ile) |
| Optimizasyon | Adam, öğrenme oranı 1e-3 |
| Batch boyutu | 256 |
| Epoch | 15 |
| Donanım | NVIDIA RTX 5070 (GPU, CUDA 12.8), PyTorch 2.11 |

**Sınıf dengesizliği** `pos_weight` ile ele alınmıştır; böylece azınlık sınıf eğitimde uygun
ağırlıkta temsil edilir.

### 4.3. Karşılaştırma Modeli (Baseline)

CNN'in başarısını bir referansa oturtmak için, alan adından elle 6 özellik (uzunluk, alt alan adı
uzunluğu, nokta sayısı, rakam oranı, Shannon entropisi, sesli harf oranı) çıkarılıp bir **Random
Forest** (200 ağaç) eğitilmiştir. Böylece "elle özellik çıkaran klasik yöntem" ile "ham veriden
öğrenen CNN" karşılaştırılabilir.

---

## 5. Deneyler ve Sonuçlar

### 5.1. Metrikler

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **CharCNN** | 0,9990 | 0,9999 | 0,9988 | **0,9994** | 0,9990 |
| Random Forest | 0,9990 | 0,9999 | 0,9988 | 0,9994 | 0,9994 |

Her iki model de test kümesinde neredeyse kusursuz sonuç vermiştir.

### 5.2. Eğitim Süreci

Eğitim boyunca doğrulama F1 skoru daha ilk epoch'tan itibaren yüksek seyretmiş, model hızla
yakınsamıştır (Şekil 1). Eğitim ve doğrulama kayıplarının düşük kalması, aşırı öğrenme
yaşanmadığını gösterir.

![Şekil 1: Eğitim grafiği (kayıp ve doğrulama F1)](assets/training_curve.png)

### 5.3. Karmaşıklık Matrisi

![Şekil 2: Karmaşıklık matrisi](assets/confusion_matrix.png)

| | Tahmin: normal | Tahmin: tünel |
|---|---|---|
| **Gerçek: normal** | 12.156 | 3 |
| **Gerçek: tünel** | 46 | 37.776 |

Toplam 49.981 test örneğinde yalnızca **49 yanlış sınıflandırma** vardır.

### 5.4. Hata Analizi

Modelin yanlış sınıflandırdığı "tünel" örnekleri incelendiğinde çarpıcı bir sonuç ortaya çıkmıştır.
Bu örnekler aslında meşru alan adlarıdır:

```
login.live.com
www.bing.com
config.edge.skype.com
```

Bunlar, saldırı PCAP kayıtlarının içindeki **arka plan normal trafiğidir**; dosya bazlı etiketleme
nedeniyle "tünel" olarak işaretlenmişlerdir. Model bunları doğru biçimde "normal" olarak tahmin
etmiştir. Yani bu durumda **model doğru, etiket yanlıştır.** Modelin hataları, veri setindeki
etiketleme gürültüsünü ortaya çıkarmıştır; bu, modelin anlamlı örüntüleri gerçekten öğrendiğinin
de bir göstergesidir.

### 5.5. Özellik Önemleri (Baseline)

Random Forest'ın özellik önemleri, tünel trafiğini en çok neyin ayırt ettiğini gösterir:

| Özellik | Önem |
|---|---|
| Uzunluk | 0,372 |
| Entropi | 0,324 |
| Rakam oranı | 0,179 |
| Sesli harf oranı | 0,085 |
| Alt alan adı uzunluğu | 0,034 |
| Nokta sayısı | 0,007 |

Uzunluk ve entropinin baskın olması, Bölüm 3.3'teki gözlemle (tünel sorgularının uzun ve rastgele
oluşu) tutarlıdır.

---

## 6. Tartışma

- **İki model de neden bu kadar başarılı?** Kullanılan iodine tabanlı exfil trafiği, çok uzun ve
  yüksek entropili sorgular ürettiği için normal trafikten güçlü biçimde ayrışır. Bu nedenle hem
  basit özellikler hem de CNN problemi kolayca çözer. CNN'in temel avantajı, bu başarıyı **elle
  özellik çıkarmadan**, doğrudan ham alan adından elde etmesidir; daha gizli/obfuske tünelleme
  tekniklerinde bu avantajın belirginleşmesi beklenir.
- **Yanlış pozitifin önemi:** Güvenlik operasyonlarında yüksek yanlış alarm oranı, ekiplerin
  alarmlara olan güvenini azaltır. Bu çalışmada yanlış pozitif sayısı çok düşüktür (3), ki bu
  pratikte arzu edilen bir sonuçtur.
- **Sınırlamalar:**
  - Saldırı trafiği tek bir araç ailesinden (iodine) gelmektedir; farklı araçlara genelleme
    ayrıca sınanmalıdır.
  - Dosya bazlı etiketleme küçük bir gürültü kaynağıdır (bkz. Bölüm 5.4).
  - Şifreli DNS (DoH/DoT) kullanıldığında sorgu adı ağ üzerinde görünmez; bu yöntem o senaryoda
    doğrudan uygulanamaz.

---

## 7. Sonuç ve Gelecek Çalışmalar

Karakter seviyesinde bir CNN, DNS tünelleme/veri sızdırma tespitinde gerçek veri üzerinde çok
yüksek başarı (F1 = 0,9994) elde etmiştir ve bunu elle özellik çıkarmadan başarmıştır. Modelin
hataları, veri setindeki etiket gürültüsünü ortaya çıkararak öğrenmenin anlamlılığını da
doğrulamıştır.

Gelecek çalışmalar için öneriler:

- **Zamansal özellikler:** Tek sorgu yerine zaman penceresi bazlı analiz (bir domaine saniyede kaç
  sorgu, toplam kaç bayt) ile davranışsal tespit.
- **Hibrit mimari:** CNN + LSTM ile hem karakter örüntülerini hem de sorgu dizilerindeki zamansal
  bağımlılıkları modelleme.
- **Genelleme:** Farklı tünelleme araçları (dnscat2, DNSExfiltrator vb.) ve daha gizli obfuskasyon
  teknikleriyle sınama.
- **Gerçek zamanlı tespit:** Modelin canlı trafik üzerinde akış hâlinde çalıştırılması.

---

## Kaynaklar

1. S. Mahdavifar, A. H. Salem, P. Victor, M. Garzon, A. H. Razavi, N. Hellberg, A. H. Lashkari,
   "Lightweight Hybrid Detection of Data Exfiltration using DNS based on Machine Learning,"
   *The 11th IEEE International Conference on Communication and Network Security (ICCNS)*, 2021.
2. Canadian Institute for Cybersecurity, "CIC-Bell-DNS-EXF-2021 Dataset,"
   University of New Brunswick. https://www.unb.ca/cic/datasets/dns-exf-2021.html
