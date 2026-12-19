"""H3: Sobel tabanlı S(x) ile bozulma tabanlı S_pert(x) karşılaştırması (sabit eşik de dahil).

Protokol eval_degraded.py ile aynı: eşik ve alpha, TEMİZ kalibrasyon çiftlerinde (%95 recall koşuluyla)
seçilir; bozulmuş test çiftlerinde sabit tutulur. Üç yöntem: sabit eşik, S_sobel, S_pert.

Kullanım:  python src/eval_h3.py --n-cal 30 --n-test 50 --seed 0 --kinds kayma_px,donme_der --out results/10a_h3_geometric.json
"""
import argparse, json, os
import numpy as np
from pcbfa import sensitivity_map
from eval_degraded import load, diffs_for, PREPS
from eval_multi import sweep, calibrate, boot_ci, ALPHAS
import degrade, spert

METHODS = ["sabit", "S_sobel", "S_pert"]


def cond_items(data, smaps, kind, level, seed):
    """Her ön işleme koşulu için {yöntem: [(fark, S, gt, ad)]}. Fark haritaları yöntemler arasında paylaşılır."""
    out = {p: {m: [] for m in METHODS} for p in PREPS}
    for i, (te, tp, gt, name) in enumerate(data):
        d, _ = diffs_for(degrade.apply(te, kind, level, seed * 100003 + i), tp)
        sob, per = smaps[name]
        for p in PREPS:
            out[p]["sabit"].append((d[p], sob, gt, name))
            out[p]["S_sobel"].append((d[p], sob, gt, name))
            out[p]["S_pert"].append((d[p], per[p], gt, name))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-cal", type=int, default=30)
    ap.add_argument("--n-test", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kinds", default=",".join(degrade.LEVELS))
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--out", default=os.path.join("results", "10_h3_results.json"))
    a = ap.parse_args()

    cal = load("trainval", a.n_cal, a.seed); test = load("test", a.n_test, a.seed)
    smaps = {}
    for te, tp, gt, name in cal + test:
        if name not in smaps:
            smaps[name] = (sensitivity_map(tp), spert.get(tp, name, a.K))
    print("Haritalar hazır:", len(smaps))

    cal_items = cond_items(cal, smaps, "temiz", None, a.seed)
    settings = {}
    for p in PREPS:
        settings[p] = {}
        for m in METHODS:
            r = calibrate(cal_items[p][m], [0.0] if m == "sabit" else ALPHAS)
            settings[p][m] = (r[1], r[2]) if r else None
        print(f"Kalibrasyon [{p}]:", settings[p])

    results = []
    conds = [("temiz", None)] + [(k, l) for k in a.kinds.split(",") for l in degrade.LEVELS[k]]
    for kind, level in conds:
        items = cond_items(test, smaps, kind, level, a.seed)
        for p in PREPS:
            for m in METHODS:
                cfg = settings[p][m]
                if cfg is None:
                    continue
                tp_, fp, g, per = sweep(items[p][m], cfg[0], cfg[1])
                lo, hi = boot_ci(per)
                results.append(dict(bozulma=kind, seviye=level, on_isleme=p, yontem=m, recall=tp_ / g,
                                    fp_per_img=fp / len(test), fp_ci=[lo, hi]))
        r = [x for x in results if x["bozulma"] == kind and x["seviye"] == level]
        f = lambda p, m: next((x for x in r if x["on_isleme"] == p and x["yontem"] == m), None)
        g = lambda x: f"FP={x['fp_per_img']:.2f} R={x['recall']:.2f}" if x else "-"
        print(f"{kind:10s} {str(level):5s} | hizalama: sabit {g(f('hizalama','sabit'))} | sobel {g(f('hizalama','S_sobel'))} | pert {g(f('hizalama','S_pert'))}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(dict(setup=dict(n_cal=len(cal), n_test=len(test), seed=a.seed, K=a.K), settings=settings, results=results),
              open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
