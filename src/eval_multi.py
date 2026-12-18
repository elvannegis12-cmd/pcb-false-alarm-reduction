"""Çok çiftli değerlendirme (H1/H3): sabit eşik vs S(x) bölgesel eşik.

Protokol (tek çiftteki 'eşiği aynı çiftte ayarla' sorununu giderir):
  1) Eşik (ve S(x) için alpha) KALİBRASYON çiftlerinde (trainval) seçilir:
     havuzlanmış recall >= %95 koşulunda toplam yanlış alarmı en düşük yapan ayar.
  2) Seçilen ayar, hiç görülmemiş TEST çiftlerinde (test.txt) sabit tutularak ölçülür.
  3) Görüntü başına yanlış alarm için bootstrap %95 güven aralığı (görüntüler üzerinden).

Kullanım:  python src/eval_multi.py --n-cal 50 --n-test 100 --seed 0
"""
import argparse, json, os, random
import cv2
import numpy as np
from pcbfa import list_pairs, load_gt, diff_map, sensitivity_map, count_detections

ALPHAS = [0, 25, 50, 100, 200, 500]
THRS = list(range(2, 101, 3))


def prepare(split, n, seed, do_align=True, do_norm=True):
    pairs = list(list_pairs(split))
    random.Random(seed).shuffle(pairs)
    items, skipped = [], 0
    for test_p, temp_p, ann_p in pairs:
        if len(items) >= n:
            break
        te = cv2.imread(test_p, cv2.IMREAD_GRAYSCALE)
        tp = cv2.imread(temp_p, cv2.IMREAD_GRAYSCALE)
        d = diff_map(te, tp, do_align, do_norm)
        if d is None:
            skipped += 1
            continue
        items.append((d, sensitivity_map(tp), load_gt(ann_p), os.path.basename(test_p)))
    return items, skipped


def sweep(items, thr, alpha):
    tp = fp = gt = 0
    per_img_fp = []
    for d, S, gtb, _ in items:
        t = thr + alpha * S if alpha else thr
        a, b, c = count_detections(d, t, gtb)
        tp += a; fp += b; gt += c
        per_img_fp.append(b)
    return tp, fp, gt, per_img_fp


def calibrate(items, alphas):
    best = None
    for alpha in alphas:
        for thr in THRS:
            tp, fp, gt, _ = sweep(items, thr, alpha)
            if gt and tp / gt >= 0.95 and (best is None or fp < best[0]):
                best = (fp, thr, alpha)
    return best


def boot_ci(x, y=None, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), (n, len(x)))
    if y is None:
        s = x[idx].mean(1)
    else:
        y = np.asarray(y, float)
        s = 1 - y[idx].sum(1) / np.maximum(x[idx].sum(1), 1e-9)   # göreli azalma
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-cal", type=int, default=50)
    ap.add_argument("--n-test", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join("results", "03_multi_pair_results.json"))
    a = ap.parse_args()

    cal, sk1 = prepare("trainval", a.n_cal, a.seed)
    test, sk2 = prepare("test", a.n_test, a.seed)
    print(f"Kalibrasyon: {len(cal)} çift (atlanan {sk1}) | Test: {len(test)} çift (atlanan {sk2})")

    b = calibrate(cal, [0])
    p = calibrate(cal, ALPHAS)
    if b is None or p is None:
        raise SystemExit("Kalibrasyonda %95 recall sağlayan ayar bulunamadı.")
    print(f"Seçilen ayar  sabit: T={b[1]} | S(x): T0={p[1]}, alpha={p[2]}")

    res = {}
    for name, (thr, alpha) in {"sabit": (b[1], 0), "S(x)": (p[1], p[2])}.items():
        tp, fp, gt, per = sweep(test, thr, alpha)
        lo, hi = boot_ci(per)
        res[name] = dict(thr=thr, alpha=alpha, tp=tp, fp=fp, gt=gt, recall=tp / gt,
                         precision=tp / max(tp + fp, 1), fp_per_img=fp / len(test),
                         fp_ci=[lo, hi], per_img_fp=per)
        print(f"[{name:5s}] recall={tp/gt:.3f}  FP/görüntü={fp/len(test):.2f} "
              f"(%95 GA {lo:.2f}-{hi:.2f})  precision={res[name]['precision']:.3f}")
    # Eşit-recall kontrolü: sabit eşiğin, S(x) ile AYNI test recall'ında ulaştığı en düşük yanlış alarm
    # (tanısal; ayar test üzerinde seçildiği için sabit eşik lehine iyimserdir, adil üst sınırdır).
    target = res["S(x)"]["recall"]
    alt = None
    for thr in range(1, 101):
        tp, fp, gt, per = sweep(test, thr, 0)
        if tp / gt >= target and (alt is None or fp < alt[0]):
            alt = (fp, thr, tp / gt, per)
    if alt:
        res["sabit_esit_recall"] = dict(thr=alt[1], fp=alt[0], recall=alt[2], fp_per_img=alt[0] / len(test))
        red_eq = 1 - res["S(x)"]["fp"] / max(alt[0], 1)
        lo_e, hi_e = boot_ci(alt[3], res["S(x)"]["per_img_fp"])
        res["relative_reduction_equal_recall"] = dict(value=red_eq, ci=[lo_e, hi_e])
        print(f"[eşit recall] sabit T={alt[1]}: recall={alt[2]:.3f}  FP/görüntü={alt[0]/len(test):.2f} "
              f"-> S(x) göreli azalma %{100*red_eq:.1f} (%95 GA %{100*lo_e:.1f} - %{100*hi_e:.1f})")
    red = 1 - res["S(x)"]["fp"] / max(res["sabit"]["fp"], 1)
    lo, hi = boot_ci(res["sabit"]["per_img_fp"], res["S(x)"]["per_img_fp"])
    print(f"Göreli yanlış alarm azalması: %{100*red:.1f} (%95 GA %{100*lo:.1f} - %{100*hi:.1f})")
    res["relative_reduction"] = dict(value=red, ci=[lo, hi])
    res["setup"] = dict(n_cal=len(cal), n_test=len(test), seed=a.seed)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
