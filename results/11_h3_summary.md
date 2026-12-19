Yanlış alarm / görüntü (FP) ve recall (R); ortalama ve en kötü değerler 15 bozulma düzeyi üzerinden. Eşikler temiz kalibrasyonda sabit.

| Ön işleme | Yöntem | FP temiz | FP ort. | FP en kötü | R temiz | R ort. | R min |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| ham | sabit | 27.40 | 44.13 | 106.94 | 1.000 | 1.000 | 0.997 |
| ham | S_sobel | 2.58 | 9.11 | 70.66 | 0.957 | 0.947 | 0.918 |
| ham | S_pert | 4.70 | 8.54 | 45.92 | 0.938 | 0.929 | 0.892 |
| hizalama | sabit | 11.28 | 11.90 | 15.18 | 0.997 | 0.995 | 0.980 |
| hizalama | S_sobel | 3.30 | 3.29 | 6.38 | 0.964 | 0.959 | 0.951 |
| hizalama | S_pert | 7.26 | 6.67 | 8.80 | 0.977 | 0.963 | 0.921 |
| norm | sabit | 29.88 | 44.55 | 111.54 | 0.990 | 0.998 | 0.990 |
| norm | S_sobel | 1.66 | 12.58 | 72.60 | 0.934 | 0.953 | 0.938 |
| norm | S_pert | 29.80 | 44.42 | 112.80 | 0.990 | 0.998 | 0.990 |
| hizalama+norm | sabit | 10.90 | 32.87 | 163.42 | 0.997 | 0.994 | 0.974 |
| hizalama+norm | S_sobel | 5.60 | 25.80 | 153.88 | 0.967 | 0.960 | 0.941 |
| hizalama+norm | S_pert | 10.88 | 32.53 | 161.76 | 0.997 | 0.994 | 0.974 |
