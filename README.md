<h1 align="center">Reducing False Alarms in Bare PCB Inspection</h1>

<p align="center">
  Referans görüntüden türetilen <b>duyarlılık haritası</b> ile çıplak PCB denetiminde <b>yanlış alarmların</b> azaltılması<br>
  <sub>YZM 209 – Sayısal Görüntü İşleme · Bireysel Proje · Elvan Negiş</sub>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white">
  <img alt="OpenCV" src="https://img.shields.io/badge/OpenCV-SIFT%20%2B%20RANSAC-5C3EE8?logo=opencv&logoColor=white">
  <img alt="YOLOv8" src="https://img.shields.io/badge/YOLOv8-Ultralytics-00A3E0">
  <img alt="Durum" src="https://img.shields.io/badge/durum-devam%20ediyor-orange">
</p>

---

## Özet

Referans karşılaştırmalı PCB denetiminde küçük kamera kaymaları ve aydınlatma farkları, özellikle bakır yol kenarlarında çok sayıda **yanlış alarm** üretir. Bu proje, şablon görüntüsünden Sobel gradyanıyla bir duyarlılık haritası `S(x)` çıkarır ve sabit eşik yerine bölgesel eşik kullanır:

```text
T(x) = T0 + α · S(x)
```

İki denetim hattı aynı protokolle karşılaştırılır:

| Hat | Yöntem | Durum |
| :--- | :--- | :---: |
| **Klasik** | SIFT + RANSAC hizalama, aydınlatma normalizasyonu, histogram eşleme, fark görüntüsü, eşikleme, morfolojik açma | ✅ |
| **YOLO** | YOLOv8s (DeepPCB), güven eşiği `c(x) = c0 + k · S(x)` | 🔄 |

## Öne Çıkan Sonuç

> [!NOTE]
> 100 görülmemiş test çiftinde `S(x)` bölgesel eşik, yanlış alarmı **%63.8** azalttı (%95 GA: %40.3 – %88.0). Bedeli: recall 0.993 → 0.937.

<p align="center">
  <img src="results/02_sensitivity_comparison.png" alt="Sabit eşik ve S(x) karşılaştırması (tek çift, ön deney)" width="900"><br>
  <sub>İlk ön deney (tek görüntü çifti): sabit eşik 25 yanlış pozitif, <code>S(x)</code> yöntemi 4. Genelleme iddiası taşımaz; aşağıdaki çok çiftli deney bunu sınar.</sub>
</p>

## Hedeflerin Durumu

Proje öneri formundaki hedeflere göre:

| Hedef | İçerik | Durum |
| :---: | :--- | :--- |
| **H1** | Baseline hattı, %95 recall'da yanlış alarm | ✅ Tamamlandı (kalibrasyon/test ayrımlı, çok çiftli) |
| **H2** | Kontrollü bozulma üreteci ve yanlış alarm–şiddet eğrileri | ✅ Tamamlandı (gamma etkisiz olduğu için Gauss gürültüsü kullanıldı) |
| **H3** | Duyarlılık haritası ve bölgesel eşik | 🟡 Sobel tabanlı `S(x)` var; bozulma tabanlı `S(x)` yok |
| **H4** | Faktöriyel değerlendirme ve HRIPCB | ⏳ Yapılmadı |
| **H5** | Teknik rapor, açık kaynak kod, README | 🔄 Devam ediyor |
| **Ek** | YOLO hattı ile karşılaştırma | 🔄 Devam ediyor |

## Değerlendirme Protokolü

- Eşikler **kalibrasyon** çiftlerinde (trainval, seed'li karıştırma) havuzlanmış recall ≥ %95 koşuluyla seçilir; **görülmemiş test** çiftlerinde sabit tutularak ölçülür.
- **Yanlış alarm:** hiçbir GT kutusuyla kesişmeyen tahmin. **Doğru tespit:** GT kutusuyla kesişen tahmin.
- Güven aralıkları, görüntüler üzerinden bootstrap (%95) ile hesaplanır.
- Bozulma deneylerinde eşikler **temiz** kalibrasyonda seçilir ve bozulmuş görüntülerde **değiştirilmez**.

## Sonuçlar

### Çok çiftli değerlendirme (H1) — 50 kalibrasyon / 100 test çifti, seed 0

| Yöntem | Recall | Yanlış alarm / görüntü (%95 GA) | Precision |
| :--- | :---: | :---: | :---: |
| Sabit eşik (T=8) | 0.993 | 9.39 (5.22 – 14.49) | 0.391 |
| `S(x)` bölgesel eşik (T0=83, α=500) | 0.937 | 3.40 (0.82 – 7.55) | 0.626 |

### Kontrollü bozulmalar altında klasik hat (H2) — 30 kalibrasyon / 50 test çifti

<p align="center">
  <img src="results/05_degradation_curves.png" alt="Bozulma şiddetine göre yanlış alarm ve recall" width="1000">
</p>

Yanlış alarm / görüntü (eşikler temiz kalibrasyonda sabit):

| Bozulma | Ham + sabit | Hizalama+norm + sabit | Hizalama+norm + `S(x)` |
| :--- | :---: | :---: | :---: |
| Temiz | 27.40 | 10.90 | 5.60 |
| Kayma 2 px | 91.38 | 12.14 | 3.02 |
| Dönme 1° | 106.94 | 9.44 | 3.48 |
| Parlaklık/kontrast ×0.7 | 6.16 | 22.40 | 14.94 |
| Gölge 0.3 | 22.18 | 13.16 | 2.20 |
| Gauss gürültüsü σ=3 | 27.42 | 163.42 | 153.88 |

<details>
<summary><b>Bulgular</b></summary>

- Hizalama geometrik bozulmaları (kayma, dönme) büyük ölçüde giderir; `S(x)` bunun üzerine ek azalma sağlar.
- Parlaklık düşüşünde normalizasyon beklenen korumayı sağlamaz.
- Düşük eşikle çalışan hizalama + normalizasyon hattı **gürültüye çok duyarlıdır** (sınırlılık).
- `S(x)` recall'u ~0.94 – 0.97 aralığında tutar; sabit eşik ~0.97 – 1.00.
- RANSAC rastgeleliği nedeniyle hizalama içeren koşullarda çalıştırmalar arası küçük farklar olabilir.

Tam sonuçlar: `results/04a_degradation_geometric.json`, `results/04b_degradation_photometric.json`.
</details>

### YOLO

*Devam ediyor; sonuçlar eklenecek.* YOLO hattı, proje öneri formundaki H1–H5'e ek olarak, klasik hatla karşılaştırma amacıyla eklenmiştir.

## Sınırlılıklar

> [!WARNING]
> - DeepPCB test görüntüleri **ikilileştirilmiştir** ve kusurların bir kısmı **yapay olarak eklenmiştir**. Deneyler, gerçek kamera görüntüsü üzerinde değil, bu açık veri kümesi üzerinde **kontrollüdür**.
> - Gamma bozulması denenmiş, görüntülerin çoğu pikseli 0/255 olduğu için etkisiz kaldığından Gauss gürültüsü ile değiştirilmiştir.
> - Sonuçlar tek seed ve sınırlı sayıda çifte dayanır. Fiziksel kartla gerçek çekim doğrulaması yapılmamıştır.

## Depo Yapısı

```text
pcb-false-alarm-reduction/
├── src/
│   ├── check_dataset.py     # veri seti kontrolü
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

```bash
pip install opencv-python numpy matplotlib
```

[DeepPCB](https://github.com/tangsanli5201/DeepPCB) veri setini `data/DeepPCB/` altına koyun (`.gitignore` kapsamındadır), ardından proje klasöründen:

```bash
python src/eval_multi.py --n-cal 50 --n-test 100 --seed 0
python src/eval_degraded.py --n-cal 30 --n-test 50 --seed 0 --kinds kayma_px,donme_der --out results/04a_degradation_geometric.json
python src/eval_degraded.py --n-cal 30 --n-test 50 --seed 0 --kinds parlaklik,gurultu,golge --out results/04b_degradation_photometric.json
python src/plot_degraded.py
```

YOLO eğitimi Colab'da (T4 GPU) yapılır; `src/yolo_prep.py` etiketleri YOLO biçimine dönüştürür.

---

<sub>Elvan Negiş · 251478063 · Samsun Üniversitesi, Yazılım Mühendisliği</sub>
