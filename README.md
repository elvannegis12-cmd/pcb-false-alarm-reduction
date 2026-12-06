# Reducing False Alarms in Bare PCB Inspection

**YZM 209 - Sayısal Görüntü İşleme** dersi kapsamında yürütülen, referans görüntüden türetilen kayma ve aydınlatma duyarlılık haritasıyla çıplak baskılı devre kartlarında (bare PCB) yanlış alarmları azaltmaya yönelik bireysel proje deposudur.

## Proje Özeti

Referans karşılaştırmalı PCB kusur tespitinde alt piksel (sub-pixel) düzeyindeki hizalama kaymaları ve aydınlatma farklılıkları, özellikle bakır yol kenarlarında yüksek sayıda yanlış pozitif (false alarm) üretmektedir. Bu projede sabit eşikleme yerine, şablon görüntüsünden Sobel gradyanı ile türetilen **duyarlılık haritası** `S(x)` üzerinden bölgesel uyarlamalı eşikleme `T(x) = T_base + α · S(x)` uygulanarak kusur yakalama oranını (recall) koruyup yanlış alarmların azaltılması amaçlanmaktadır.

## Karşılaştırma Görseli (1. Hafta İlk Deney)

![Hassasiyet Haritası ve Sabit Eşik Karşılaştırması](results/02_sensitivity_comparison.png)

## İlk Deney Sonuçları (Tek Görüntü Çifti — `00041000`)

DeepPCB veri setinden seçilen `640×640` boyutlu `00041000` görüntü çifti üzerinde (`10` gerçek kusur kutusu) SIFT + RANSAC hizalama, aydınlatma normalizasyonu ve histogram eşleme sonrası `%95` recall koşulunu sağlayan en düşük yanlış alarmlı eşikler karşılaştırılmıştır:

| Yöntem | TP | Yanlış Pozitif (FP) | FN | Precision | Recall | F1 Skoru |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Sabit Eşikleme (Baseline) | 10 | 25 | 0 | 0.286 | 1.000 | 0.444 |
| Duyarlılık Haritası + Bölgesel Eşik (`S(x)`) | 10 | 4 | 0 | 0.714 | 1.000 | 0.833 |

> **Not:** Mevcut sonuçlar `1. Hafta` kapsamında tek görüntü çiftiyle sınırlıdır. Çoklu görüntü değerlendirmesi, kontrollü bozulma üreteci ve HRIPCB genelleme deneyleri sonraki haftalarda eklenecektir.

## Depo Yapısı

```text
pcb-false-alarm-reduction/
├── src/
│   ├── check_dataset.py          # DeepPCB doğrulama ve temel fark/Otsu kontrolü
│   └── sensitivity_map.py        # SIFT-RANSAC hizalama, S(x) duyarlılık haritası ve eşik taraması
├── results/
│   ├── 01_sample_check.png       # İlk örnek görüntü ve Otsu baseline çıktısı
│   └── 02_sensitivity_comparison.png  # Sabit eşik vs. S(x) yöntem karşılaştırma görseli
├── .gitignore                    # venv/ ve data/DeepPCB/ hariç tutulur
└── README.md
```

## Kurulum ve Çalıştırma

1. Sanal ortamı etkinleştirip gerekli kütüphaneleri yükleyin (`opencv-python`, `numpy`, `matplotlib`).
2. [DeepPCB](https://github.com/tangsanli5201/DeepPCB) veri setini `data/DeepPCB/` klasörüne yerleştirin (`.gitignore` kapsamında depoya dahil edilmemektedir).
3. Betikleri çalıştırın:

```bash
python src/check_dataset.py
python src/sensitivity_map.py
```

## Geliştirici

- **Elvan Negiş** (`251478063`) — Bireysel Proje
