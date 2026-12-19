"""Kontrol: 'norm' koşulunda fark haritası doygun mu? (H3 bulgusunun açıklaması)

T=5 sabit eşik ile S_pert'in T0+alpha*S eşiğinin (kalibrasyonda seçilen T0=53, alpha=200) yanlış alarm sayılarını ve
5'in üzerindeki fark piksellerinin ne kadarının >=250 olduğunu yazdırır. Kullanım:  python src/check_saturation.py
"""
import os, random
import numpy as np, cv2
from pcbfa import list_pairs, load_gt, normalize_illumination, count_detections
import spert

pairs = list(list_pairs("test")); random.Random(0).shuffle(pairs)
fp_s = fp_p = 0; frac = []; sat = []
for te_p, tp_p, an_p in pairs[:20]:
    te = cv2.imread(te_p, 0); tp = cv2.imread(tp_p, 0); gt = load_gt(an_p)
    d = cv2.absdiff(normalize_illumination(te, tp), tp).astype(np.float32)
    S = spert.get(tp, os.path.basename(te_p))["norm"]
    fp_s += count_detections(d, 5, gt)[1]; fp_p += count_detections(d, 53 + 200 * S, gt)[1]
    hi = d > 5; frac.append(hi.mean()); sat.append((d[hi] >= 250).mean() if hi.any() else 0)
print(f"20 test görüntüsü, 'norm' koşulu: yanlış alarm toplamı  sabit T=5: {fp_s} | S_pert (53+200*S): {fp_p}")
print(f"fark>5 piksel oranı: {np.mean(frac):.4f}; bunların >=250 olanı: {np.mean(sat):.3f}; S_pert ile eşiğin üst sınırı: {53 + 200}")
