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
| **YOLO** | YOLOv8s (DeepPCB), güven eşiği `c(x) = c0 + k · S(x)` | ✅ |

## Öne Çıkan Sonuç

> [!NOTE]
> 100 görülmemiş test çiftinde `S(x)` bölgesel eşik, yanlış alarmı **%63.8** azalttı (%95 GA: %40.3 – %88.0). Bedeli: recall 0.993 → 0.937.

<p align="center">
  <img src="results/02_sensitivity_comparison.png" alt="Sabit eşik ve S(x) karşılaştırması (tek çift, ön deney)" width="900"><br>
  <sub>İlk ön deney (tek görüntü çifti): sabit eşik 25 yanlış pozitif, <code>S(x)</code> yöntemi 4. Genelleme iddiası taşımaz; aşağıdaki çok çiftli deney bunu sınar.</sub>
</p>

**Ana bulgular**

- **Klasik hat:** `S(x)` yanlış alarmı belirgin azaltır; en iyi koşul yalnız hizalama + harita (15 bozulma düzeyi ortalamasında 3.29 yanlış alarm / görüntü).
- **YOLO:** Bu veri setinde ham girdide çok az yanlış alarm verir (0.33), ancak recall bozulmada düşer ve haritadan tutarlı bir yarar görmez.
- **Normalizasyon:** İkilileştirilmiş görüntülerde fark haritasını doygun hâle getirir ve iki hatta da zarar verir.

## Hedeflerin Durumu

Proje öneri formundaki hedeflere göre:

| Hedef | İçerik | Durum |
| :---: | :--- | :--- |
| **H1** | Baseline hattı, %95 recall'da yanlış alarm | ✅ Tamamlandı (kalibrasyon/test ayrımlı, çok çiftli) |
| **H2** | Kontrollü bozulma üreteci ve yanlış alarm–şiddet eğrileri | ✅ Tamamlandı (gamma etkisiz olduğu için Gauss gürültüsü kullanıldı) |
| **H3** | Duyarlılık haritası ve bölgesel eşik | ✅ Tamamlandı (Sobel tabanlı `S(x)` ve bozulma tabanlı `S_pert` karşılaştırıldı; `S_pert` Sobel vekilinden daha iyi çıkmadı) |
| **H4** | Faktöriyel değerlendirme ve HRIPCB | 🟡 DeepPCB'de iki hat için tamamlandı; HRIPCB yapılmadı |
| **H5** | Teknik rapor, açık kaynak kod, README | 🔄 Devam ediyor |
| **Ek** | YOLO hattı ile karşılaştırma | ✅ Tamamlandı |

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

### Duyarlılık haritası karşılaştırması (H3) — 30 kalibrasyon / 50 test çifti

Üç yöntem aynı protokolle karşılaştırılır: sabit eşik, **Sobel tabanlı** `S(x)` ve formda tanımlanan **bozulma tabanlı** `S_pert(x)` (şablona K=8 rastgele kayma, dönme, parlaklık-kontrast ve gölge bozulması uygulanıp sahte farkların ortalaması alınır; etiketli veri gerektirmez). Değerler 15 bozulma düzeyi üzerinden:

| Ön işleme | Yöntem | Yanlış alarm ort. | Yanlış alarm en kötü | Recall ort. | Recall min |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Ham | Sabit | 44.13 | 106.94 | 1.000 | 0.997 |
| Ham | Sobel `S(x)` | 9.11 | 70.66 | 0.947 | 0.918 |
| Ham | `S_pert` | 8.54 | 45.92 | 0.929 | 0.892 |
| Hizalama | Sabit | 11.90 | 15.18 | 0.995 | 0.980 |
| Hizalama | Sobel `S(x)` | 3.29 | 6.38 | 0.959 | 0.951 |
| Hizalama | `S_pert` | 6.67 | 8.80 | 0.963 | 0.921 |
| Normalizasyon | Sabit | 44.55 | 111.54 | 0.998 | 0.990 |
| Normalizasyon | Sobel `S(x)` | 12.58 | 72.60 | 0.953 | 0.938 |
| Normalizasyon | `S_pert` | 44.42 | 112.80 | 0.998 | 0.990 |
| Hizalama + norm. | Sabit | 32.87 | 163.42 | 0.994 | 0.974 |
| Hizalama + norm. | Sobel `S(x)` | 25.80 | 153.88 | 0.960 | 0.941 |
| Hizalama + norm. | `S_pert` | 32.53 | 161.76 | 0.994 | 0.974 |

<details>
<summary><b>Bulgular</b></summary>

- Bozulma tabanlı harita, bu deneylerde Sobel tabanlı vekilden **daha iyi sonuç vermedi**. Hizalamada sabit eşiği azaltır (11.90 → 6.67) ama Sobel'in (3.29) gerisinde kalır.
- Ham girdide en kötü durumda daha iyidir (45.92 / 70.66), ancak recall daha düşüktür.
- Normalizasyonlu koşullarda `S_pert` sabit eşikten ayrışmaz. Neden: `check_saturation.py` ile ölçülen fark haritası doygundur; 5'in üzerindeki fark piksellerinin yaklaşık %94'ü ≥250'dir. Kalibrasyonda seçilen T0=53 ve α=200 ile eşik en fazla 253 olur ve doygun farkı bastıramaz. Sobel haritasında α=500 olduğundan eşik 255'in üstüne çıkabilir.
- `S_pert` üretiminde gürültü bozulması kullanılmaz, testte kullanılır (aile dışı kontrol); kayma, dönme, parlaklık ve gölge ise hem üretimde hem testte vardır.

Tam sonuçlar: `results/10a_h3_geometric.json`, `results/10b_h3_photometric.json`, `results/11_h3_summary.md`.
</details>

### YOLO ve klasik hattın karşılaştırması (ek hedef, H4 kapsamı)

YOLOv8s, DeepPCB eğitim bölümüyle (850 görüntü; 150 doğrulama, 500 test) Colab T4'te en fazla 50 epoch eğitilmiştir. Klasik hatla aynı çiftler, aynı bozulmalar ve aynı protokol kullanılır; güven eşiği temiz kalibrasyonda seçilip sabit tutulur.

**Temiz test kümesi (500 görüntü, Ultralytics ölçütleri):** mAP50 **0.967** · mAP50-95 0.697 · precision 0.950 · recall 0.928

<p align="center">
  <img src="results/09_classical_vs_yolo.png" alt="Klasik hat ve YOLO: 8 koşul" width="1000">
</p>

Sekiz koşulun (hizalama × normalizasyon × `S(x)` haritası) 15 bozulma düzeyi üzerindeki özeti:

| Hizalama | Norm. | Harita | Klasik FP ort. | Klasik R min | YOLO FP ort. | YOLO R min |
| :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| – | – | – | 44.13 | 0.997 | 0.33 | 0.754 |
| – | – | ✓ | 9.11 | 0.918 | 0.45 | 0.839 |
| ✓ | – | – | 11.90 | 0.980 | 1.41 | 0.757 |
| ✓ | – | ✓ | 3.29 | 0.951 | 1.13 | 0.751 |
| – | ✓ | – | 44.55 | 0.990 | 6.80 | 0.351 |
| – | ✓ | ✓ | 12.58 | 0.938 | 6.48 | 0.351 |
| ✓ | ✓ | – | 32.87 | 0.974 | 8.87 | 0.580 |
| ✓ | ✓ | ✓ | 25.80 | 0.941 | 7.57 | 0.567 |

<details>
<summary><b>Bulgular</b></summary>

- YOLO en az yanlış alarmı ham girdide verir (0.33); klasik hattın en iyisinden (3.29) yaklaşık on kat düşüktür. Ancak recall bozulmada düşer (en kötü 0.754, gürültü σ=10) ve klasik hat `S(x)` ile 0.95 civarında kalır.
- `S(x)` haritası YOLO'ya tutarlı katkı sağlamaz: ham girdide 0.33 → 0.45, hizalamada 1.41 → 1.13; güven aralıkları örtüşür.
- Normalizasyon YOLO'da yanlış alarmı artırır ve recall'u 0.35'e kadar düşürür; ön işleme, ön işlemeyle eğitilmemiş bir dedektör için zararlı olabilir (hipotez).
- Karşılaştırma notları: YOLO 850 etiketli görüntüyle eğitilmiştir, klasik hat ve `S(x)` etiketli veri gerektirmez; Ultralytics mAP'i sınıf ve IoU temelli, yanlış alarm karşılaştırması ise gevşek kesişim kuralıyla yapılır; iki hat eşit recall'da karşılaştırılmamıştır.

Tam sonuçlar: `results/06_yolo_degradation.json`, `results/07_yolo_clean_test.json`, `results/08_factorial_summary.md`.
</details>

## Sınırlılıklar

> [!WARNING]
> - DeepPCB test görüntüleri **ikilileştirilmiştir** ve kusurların bir kısmı **yapay olarak eklenmiştir**. Deneyler, gerçek kamera görüntüsü üzerinde değil, bu açık veri kümesi üzerinde **kontrollüdür**.
> - Gamma bozulması denenmiş, görüntülerin çoğu pikseli 0/255 olduğu için etkisiz kaldığından Gauss gürültüsü ile değiştirilmiştir.
> - Sonuçlar tek seed ve sınırlı sayıda çifte dayanır. Fiziksel kartla gerçek çekim doğrulaması yapılmamıştır.
> - HRIPCB üzerinde genelleme yapılmamıştır; sonuçlar yalnızca DeepPCB içindir.
> - `S_pert` sonucu `α` ızgarasına (en çok 500) bağlı olabilir; ızgara genişletilmemiştir.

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
│   ├── spert.py             # bozulma tabanlı duyarlılık haritası S_pert (H3)
│   ├── eval_h3.py           # sabit / Sobel / S_pert karşılaştırması (H3)
│   ├── summarize_h3.py      # H3 özet tablosu
│   ├── check_saturation.py  # normalizasyonda fark haritası doygunluk kontrolü
│   ├── yolo_prep.py         # DeepPCB -> YOLO biçimi
│   ├── yolo_eval.py         # bozulma altında YOLO
│   └── summarize_factorial.py  # klasik ve YOLO için 8 koşullu özet (H4)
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
python src/eval_h3.py --n-cal 30 --n-test 50 --seed 0 --kinds kayma_px,donme_der --out results/10a_h3_geometric.json
python src/eval_h3.py --n-cal 30 --n-test 50 --seed 0 --kinds parlaklik,gurultu,golge --out results/10b_h3_photometric.json
python src/summarize_h3.py
python src/check_saturation.py
```

YOLO eğitimi Colab'da (T4 GPU) yapılır; `src/yolo_prep.py` etiketleri YOLO biçimine dönüştürür, `src/yolo_eval.py` bozulma altında değerlendirir. Colab çıktısı `results/06_yolo_degradation.json` ve `results/07_yolo_clean_test.json` dosyalarına konur; ardından:

```bash
python src/summarize_factorial.py
```

---

<sub>Elvan Negiş · 251478063 · Samsun Üniversitesi, Yazılım Mühendisliği</sub>
