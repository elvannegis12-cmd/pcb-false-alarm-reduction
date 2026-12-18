"""YOLO hattı: bozulma altında yanlış alarm ve recall (H4/H5). Klasik hatla AYNI protokol.

- Aynı çiftler: eval_degraded.load ile aynı seed'li karıştırma (kalibrasyon = trainval'in ilk n_cal
  çifti; bunlar YOLO'nun 'val' bölmesindedir, eğitimde kullanılmadı. Test = test.txt'nin ilk n_test çifti).
- Aynı bozulmalar (degrade.py) ve aynı dört ön işleme koşulu: ham, hizalama, norm, hizalama+norm.
- Güven eşiği TEMİZ kalibrasyon çiftlerinde, havuzlanmış recall >= %95 koşuluyla, yanlış alarmı
  en az yapan değer olarak seçilir ve bozulmuş test çiftlerinde SABİT tutulur.
- Yöntemler: sabit güven eşiği c0  ve  harita destekli c(x)=c0+k*S(x)  (S: kutu merkezindeki duyarlılık).
- Eşleştirme kuralı klasik hatla aynı: GT kutusuyla kesişen tahmin = doğru, hiçbiriyle kesişmeyen = yanlış alarm
  (sınıf etiketi dikkate alınmaz; klasik hat sınıf üretmediği için karşılaştırma buna dayanır).

Kullanım:  python src/yolo_eval.py --weights runs/deeppcb_v8s/weights/best.pt
"""
import argparse, json, os
import numpy as np
import cv2
from pcbfa import sensitivity_map, align, normalize_illumination
from eval_degraded import load, PREPS
from eval_multi import boot_ci
import degrade

K_GRID = [0.0, 0.1, 0.2, 0.3, 0.5, 1.0]
C_GRID = np.round(np.arange(0.01, 0.96, 0.01), 2)


def make_inputs(te, tp):
    """Dört ön işleme koşulu için uint8 girdi görüntüleri. Hizalama başarısızsa görüntü olduğu gibi kalır."""
    a = align(te, tp)
    failed = a is None
    if failed:
        a = te
    return {"ham": te, "hizalama": a, "norm": normalize_illumination(te, tp),
            "hizalama+norm": normalize_illumination(a, tp)}, failed


def predict(model, imgs, conf=0.001, imgsz=640):
    """Ultralytics ile tahmin. Her görüntü için (N,5) dizi: x1,y1,x2,y2,conf."""
    rgb = [cv2.cvtColor(i, cv2.COLOR_GRAY2BGR) for i in imgs]
    out = []
    for r in model.predict(rgb, imgsz=imgsz, conf=conf, verbose=False):
        b = r.boxes
        out.append(np.concatenate([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None]], 1)
                   if len(b) else np.zeros((0, 5), np.float32))
    return out


def count(preds, S, gt, c0, k):
    """c0 + k*S(merkez) üzerindeki tahminleri tut; (tp, fp, n_gt) döndür."""
    hit, fp = set(), 0
    for x1, y1, x2, y2, c in preds:
        cx = int(np.clip((x1 + x2) / 2, 0, S.shape[1] - 1)); cy = int(np.clip((y1 + y2) / 2, 0, S.shape[0] - 1))
        if c <= c0 + k * S[cy, cx]:
            continue
        matched = False
        for j, (gx1, gy1, gx2, gy2, _) in enumerate(gt):
            if max(x1, gx1) < min(x2, gx2) and max(y1, gy1) < min(y2, gy2):
                hit.add(j); matched = True
        if not matched:
            fp += 1
    return len(hit), fp, len(gt)


def sweep(items, c0, k):
    tp = fp = g = 0; per = []
    for preds, S, gt in items:
        a, b, c = count(preds, S, gt, c0, k)
        tp += a; fp += b; g += c; per.append(b)
    return tp, fp, g, per


def calibrate(items, ks):
    best = None
    for k in ks:
        for c0 in C_GRID:
            tp, fp, g, _ = sweep(items, c0, k)
            if g and tp / g >= 0.95 and (best is None or fp < best[0]):
                best = (fp, float(c0), k)
    return best


def build(model, data, kind, level, seed, predict_fn=predict):
    """Her ön işleme koşulu için (tahminler, S, GT) listesi."""
    per_prep = {p: [] for p in PREPS}
    fails = 0
    for i, (te, tp, gt, name) in enumerate(data):
        d = degrade.apply(te, kind, level, seed * 100003 + i)
        inputs, failed = make_inputs(d, tp)
        fails += failed
        S = sensitivity_map(tp)
        for p in PREPS:
            per_prep[p].append((inputs[p], S, gt))
    out = {}
    for p in PREPS:
        preds = predict_fn(model, [x[0] for x in per_prep[p]])
        out[p] = [(pr, x[1], x[2]) for pr, x in zip(preds, per_prep[p])]
    return out, fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--n-cal", type=int, default=30)
    ap.add_argument("--n-test", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join("results", "06_yolo_degradation.json"))
    a = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(a.weights)
    run(model, a)


def run(model, a, predict_fn=predict):
    cal = load("trainval", a.n_cal, a.seed)
    test = load("test", a.n_test, a.seed)
    cal_items, _ = build(model, cal, "temiz", None, a.seed, predict_fn)
    settings = {}
    for p in PREPS:
        b = calibrate(cal_items[p], [0.0]); s = calibrate(cal_items[p], K_GRID)
        settings[p] = {"sabit": (b[1], 0.0) if b else None, "S(x)": (s[1], s[2]) if s else None}
        print(f"Kalibrasyon [{p}]: sabit={settings[p]['sabit']}  S(x)={settings[p]['S(x)']}")
    results = []
    conds = [("temiz", None)] + [(k, l) for k in degrade.LEVELS for l in degrade.LEVELS[k]]
    for kind, level in conds:
        items, fails = build(model, test, kind, level, a.seed, predict_fn)
        for p in PREPS:
            for meth, cfg in settings[p].items():
                if cfg is None:
                    continue
                tp, fp, g, per = sweep(items[p], cfg[0], cfg[1])
                lo, hi = boot_ci(per)
                results.append(dict(bozulma=kind, seviye=level, on_isleme=p, yontem=meth, recall=tp / g,
                                    fp_per_img=fp / len(test), fp_ci=[lo, hi], hizalama_basarisiz=int(fails)))
        r = [x for x in results if x["bozulma"] == kind and x["seviye"] == level]
        pick = lambda p, m: next((x for x in r if x["on_isleme"] == p and x["yontem"] == m), None)
        fmt = lambda x: f"FP={x['fp_per_img']:.2f} R={x['recall']:.2f}" if x else "-"
        print(f"{kind:10s} {str(level):5s} | ham/sabit {fmt(pick('ham','sabit'))} | hiz+norm/sabit "
              f"{fmt(pick('hizalama+norm','sabit'))} | hiz+norm/S(x) {fmt(pick('hizalama+norm','S(x)'))}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(dict(setup=dict(n_cal=len(cal), n_test=len(test), seed=a.seed), settings=settings,
                   results=results), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
