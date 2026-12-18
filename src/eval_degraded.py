"""Bozulma altında klasik hat (H2): yanlış alarm ve recall, bozulma şiddetine göre.

Protokol:
  - Her ön işleme koşulu (ham, hizalama, normalizasyon, ikisi) için eşik, TEMİZ kalibrasyon
    çiftlerinde %95 recall koşuluyla seçilir ve BOZULMUŞ test çiftlerinde SABİT tutulur
    (gerçek kullanımda eşik tekrar ayarlanamaz).
  - Yöntemler: sabit eşik ve S(x) bölgesel eşik (alpha kalibrasyonda seçilir).
  - Bozulma, hizalamadan önce test görüntüsüne uygulanır (degrade.py), seed'li.

Kullanım:  python src/eval_degraded.py --n-cal 30 --n-test 50 --seed 0
"""
import argparse, json, os, random
import cv2
import numpy as np
from pcbfa import list_pairs, load_gt, align, normalize_illumination, sensitivity_map
from eval_multi import sweep, calibrate, boot_ci, ALPHAS
import degrade

PREPS = ["ham", "hizalama", "norm", "hizalama+norm"]


def diffs_for(te, tp):
    """Dört ön işleme koşulunun fark haritaları. Hizalama başarısızsa görüntü olduğu gibi kullanılır."""
    a = align(te, tp)
    failed = a is None
    if failed:
        a = te
    out = {
        "ham": cv2.absdiff(te, tp),
        "hizalama": cv2.absdiff(a, tp),
        "norm": cv2.absdiff(normalize_illumination(te, tp), tp),
        "hizalama+norm": cv2.absdiff(normalize_illumination(a, tp), tp),
    }
    return {k: v.astype(np.float32) for k, v in out.items()}, failed


def load(split, n, seed):
    pairs = list(list_pairs(split))
    random.Random(seed).shuffle(pairs)
    res = []
    for te_p, tp_p, an_p in pairs[:n]:
        res.append((cv2.imread(te_p, 0), cv2.imread(tp_p, 0), load_gt(an_p), os.path.basename(te_p)))
    return res


def build_items(data, kind, level, seed):
    items = {p: [] for p in PREPS}
    fails = 0
    for i, (te, tp, gt, name) in enumerate(data):
        d, failed = diffs_for(degrade.apply(te, kind, level, seed * 100003 + i), tp)
        fails += failed
        S = sensitivity_map(tp)
        for p in PREPS:
            items[p].append((d[p], S, gt, name))
    return items, fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-cal", type=int, default=30)
    ap.add_argument("--n-test", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join("results", "04_degradation_results.json"))
    ap.add_argument("--kinds", default=",".join(degrade.LEVELS))
    a = ap.parse_args()

    cal = load("trainval", a.n_cal, a.seed)
    test = load("test", a.n_test, a.seed)

    cal_items, _ = build_items(cal, "temiz", None, a.seed)
    settings = {}
    for p in PREPS:
        b = calibrate(cal_items[p], [0])
        s = calibrate(cal_items[p], ALPHAS)
        settings[p] = {"sabit": (b[1], 0) if b else None, "S(x)": (s[1], s[2]) if s else None}
        print(f"Kalibrasyon [{p}]: sabit={settings[p]['sabit']}  S(x)={settings[p]['S(x)']}")

    results = []
    conds = [("temiz", None)] + [(k, l) for k in a.kinds.split(",") for l in degrade.LEVELS[k]]
    for kind, level in conds:
        items, fails = build_items(test, kind, level, a.seed)
        for p in PREPS:
            for meth, cfg in settings[p].items():
                if cfg is None:
                    continue
                tp_, fp, gt, per = sweep(items[p], cfg[0], cfg[1])
                lo, hi = boot_ci(per)
                results.append(dict(bozulma=kind, seviye=level, on_isleme=p, yontem=meth,
                                    recall=tp_ / gt, fp_per_img=fp / len(test), fp_ci=[lo, hi],
                                    hizalama_basarisiz=int(fails)))
        r = [x for x in results if x["bozulma"] == kind and x["seviye"] == level]
        pick = lambda p, m: next(x for x in r if x["on_isleme"] == p and x["yontem"] == m)
        print(f"{kind:10s} {str(level):5s} | ham/sabit FP={pick('ham','sabit')['fp_per_img']:.2f} R={pick('ham','sabit')['recall']:.2f}"
              f" | hiz+norm/sabit FP={pick('hizalama+norm','sabit')['fp_per_img']:.2f} R={pick('hizalama+norm','sabit')['recall']:.2f}"
              f" | hiz+norm/S(x) FP={pick('hizalama+norm','S(x)')['fp_per_img']:.2f} R={pick('hizalama+norm','S(x)')['recall']:.2f}"
              f" | hizalama hatası={fails}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(dict(setup=dict(n_cal=len(cal), n_test=len(test), seed=a.seed), settings=settings,
                   results=results), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
