# Reducing False Alarms in Bare PCB Inspection

**YZM 209 - Sayısal Görüntü İşleme** dersi kapsamında yürütülen bireysel proje deposudur. Referans görüntüden türetilen bir duyarlılık haritasıyla, çıplak baskılı devre kartlarının (bare PCB) referans karşılaştırmalı denetiminde **yanlış alarmların** azaltılması hedeflenmektedir.

## Proje Özeti

Referans karşılaştırmalı kusur tespitinde alt piksel düzeyindeki hizalama kaymaları ve aydınlatma farkları, özellikle bakır yol kenarlarında çok sayıda yanlış pozitif üretir. Bu projede şablon görüntüsünden Sobel gradyanıyla bir duyarlılık haritası `S(x)` çıkarılır ve sabit eşik yerine bölgesel eşik `T(x) = T0 + α · S(x)` kullanılır. İki denetim hattı karşılaştırılmaktadır:

1. **Klasik hat:** SIFT + RANSAC hizalama, aydınlatma normalizasyonu, histogram eşleme, fark görüntüsü, eşikleme, morfolojik açma.
2. **YOLO hattı:** YOLOv8s, DeepPCB üzerinde eğitilir; haritanın güven eşiğine eklenmesi `c(x) = c0 + k · S(x)` denenir. *(devam ediyor)*

## Değerlendirme Protokolü

- Eşikler **kalibrasyon** çiftlerinde (trainval'den, seed'li karıştırma) havuzlanmış recall ≥ %95 koşuluyla seçilir; **görülmemiş test** çiftlerinde sabit tutularak ölçülür.
- Yanlış alarm: hiçbir GT kutusuyla kesişmeyen tahmin. Doğru tespit: GT kutusuyla kesişen tahmin.
- Güven aralıkları, görüntüler üzerinden bootstrap (%95) ile hesaplanır.
- Bozulma deneylerinde eşikler **temiz** kalibrasyonda seçilir ve bozulmuş test görüntülerinde **değiştirilmez**.

## Hedeflerin Durumu (proje öneri formuna göre)

| Hedef | İçerik | Durum |
| :--- | :--- | :--- |
| H1 | Baseline hattı, %95 recall'da yanlış alarm | Tamamlandı (çok çiftli, kalibrasyon/test ayrımlı) |
| H2 | Kontrollü bozulma üreteci ve yanlış alarm–şiddet eğrileri | Tamamlandı (gamma etkisiz olduğu için Gauss gürültüsü ile değiştirildi) |
| H3 | Duyarlılık haritası ve bölgesel eşik | Sobel tabanlı `S(x)` ile yapıldı; bozulma tabanlı `S(x)` henüz yok |
| H4 | Faktöriyel değerlendirme (hizalama × normalizasyon × harita) ve HRIPCB | Henüz yapılmadı |
| H5 | Teknik rapor, açık kaynak kod, README | Devam ediyor |
| Ek | YOLO hattı ile karşılaştırma | Devam ediyor |

## Sonuçlar

### Çok çiftli değerlendirme (H1) — 50 kalibrasyon / 100 test çifti, seed 0

| Yöntem | Recall | Yanlış alarm / görüntü (%95 GA) | Precision |
| :--- | :---: | :---: | :---: |
| Sabit eşik (T=8) | 0.993 | 9.39 (5.22–14.49) | 0.391 |
| `S(x)` bölgesel eşik (T0=83, α=500) | 0.937 | 3.40 (0.82–7.55) | 0.626 |

Yanlış alarmda göreli azalma **%63.8** (%95 GA %40.3–88.0). `S(x)` recall'u düşürür (0.993 → 0.937); bu bir bedeldir.

### Kontrollü bozulmalar altında klasik hat (H2) — 30 kalibrasyon / 50 test çifti

Yanlış alarm / görüntü (eşikler temiz kalibrasyonda sabit):

| Bozulma | Ham + sabit | Hizalama+norm + sabit | Hizalama+norm + `S(x)` |
| :--- | :---: | :---: | :---: |
| Temiz | 27.40 | 10.90 | 5.60 |
| Kayma 2 px | 91.38 | 12.14 | 3.02 |
| Dönme 1° | 106.94 | 9.44 | 3.48 |
| Parlaklık/kontrast ×0.7 | 6.16 | 22.40 | 14.94 |
| Gölge 0.3 | 22.18 | 13.16 | 2.20 |
| Gauss gürültüsü σ=3 | 27.42 | 163.42 | 153.88 |

Bulgular:
- Hizalama, geometrik bozulmaları (kayma, dönme) büyük ölçüde giderir; `S(x)` bunun üzerine ek azalma sağlar.
- Parlaklık düşüşünde normalizasyon beklenen korumayı sağlamaz.
- **Sınırlılık:** Düşük eşikle çalışan hizalama+normalizasyon hattı gürültüye çok duyarlıdır.
- `S(x)` recall'u ~0.94–0.97 aralığında tutar; sabit eşik ~0.97–1.00.

Tam sonuçlar ve eğriler: `results/04a_*.json`, `results/04b_*.json`, `results/05_degradation_curves.png`.
RANSAC rastgeleliği nedeniyle hizalama içeren koşullarda çalıştırmalar arası küçük farklar olabilir.

### YOLO (ek hedef)
*Devam ediyor; sonuçlar eklenecek.* YOLO hattı, proje öneri formundaki H1–H5'e ek olarak, klasik hatla karşılaştırma amacıyla eklenmiştir.

## Sınırlılıklar

- DeepPCB test görüntüleri **ikilileştirilmiştir** ve kusurların bir kısmı **yapay olarak eklenmiştir**. Bozulmalar, gerçek kamera görüntüsü üzerinde değil, bu açık veri kümesi üzerinde kontrollü deneydir.
- Gamma bozulması denenmiş, görüntüler (çoğu piksel 0/255) ikili olduğu için etkisiz kaldığından Gauss gürültüsü ile değiştirilmiştir.
- Sonuçlar tek seed ve sınırlı sayıda çifte dayanır. Fiziksel kartla gerçek çekim doğrulaması yapılmamıştır.

## Depo Yapısı

```text
pcb-false-alarm-reduction/
├── src/
│   ├── check_dataset.py     # DeepPCB doğrulama ve temel fark/Otsu kontrolü
│   ├── sensitivity_map.py   # ilk (tek çift) deney
│   ├── pcbfa.py             # ortak fonksiyonlar: hizalama, normalizasyon, S(x), değerlendirme
│   ├── eval_multi.py        # çok çiftli değerlendirme (H1)
│   ├── degrade.py           # kontrollü bozulma üreteci (H2)
│   ├── eval_degraded.py     # bozulma altında klasik hat (H2)
│   ├── plot_degraded.py     # bozulma eğrileri
│   ├── yolo_prep.py         # DeepPCB -> YOLO biçimi
│   └── yolo_eval.py         # bozulma altında YOLO
├── results/                 # JSON sonuçları ve grafikler
└── README.md
```

## Kurulum ve Çalıştırma

1. `pip install opencv-python numpy matplotlib`
2. [DeepPCB](https://github.com/tangsanli5201/DeepPCB) veri setini `data/DeepPCB/` altına koyun (`.gitignore` kapsamındadır).
3. Proje klasöründen çalıştırın:

```bash
python src/eval_multi.py --n-cal 50 --n-test 100 --seed 0
python src/eval_degraded.py --n-cal 30 --n-test 50 --seed 0 --kinds kayma_px,donme_der --out results/04a_degradation_geometric.json
python src/eval_degraded.py --n-cal 30 --n-test 50 --seed 0 --kinds parlaklik,gurultu,golge --out results/04b_degradation_photometric.json
python src/plot_degraded.py
```

YOLO eğitimi Colab'da (T4 GPU) yapılır; `src/yolo_prep.py` etiketleri dönüştürür.

## Geliştirici

- **Elvan Negiş** (`251478063`) — Bireysel Proje
