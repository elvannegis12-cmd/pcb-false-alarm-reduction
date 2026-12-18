"""Faktöriyel özet (H4, DeepPCB kısmı): klasik hat ve YOLO hattı, 8 koşul (hizalama x normalizasyon x harita).

Girdi : results/04a_*.json, 04b_*.json (klasik) ve 06_yolo_degradation.json (YOLO)
Çıktı : results/08_factorial_summary.md / .csv  ve  results/09_classical_vs_yolo.png

Her koşul için: temiz girdide yanlış alarm/recall; 15 bozulma düzeyi (5 tür x 3 şiddet) üzerinde
ortalama ve en kötü yanlış alarm, ortalama ve en düşük recall. Eşikler temiz kalibrasyonda sabittir.

Kullanım:  python src/summarize_factorial.py
"""
import argparse, csv, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PREPS = ["ham", "hizalama", "norm", "hizalama+norm"]
METHODS = ["sabit", "S(x)"]
FLAGS = {"ham": ("–", "–"), "hizalama": ("✓", "–"), "norm": ("–", "✓"), "hizalama+norm": ("✓", "✓")}


def load(paths):
    res = []
    for p in paths:
        res += json.load(open(p))["results"]
    return res


def summarize(results):
    out = {}
    for p in PREPS:
        for m in METHODS:
            rows = [r for r in results if r["on_isleme"] == p and r["yontem"] == m]
            clean = [r for r in rows if r["bozulma"] == "temiz"]
            deg = [r for r in rows if r["bozulma"] != "temiz"]
            if not clean or not deg:
                continue
            fp = np.array([r["fp_per_img"] for r in deg]); rc = np.array([r["recall"] for r in deg])
            out[(p, m)] = dict(fp_clean=clean[0]["fp_per_img"], rc_clean=clean[0]["recall"],
                               fp_mean=fp.mean(), fp_max=fp.max(), rc_mean=rc.mean(), rc_min=rc.min(), n=len(deg))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classic", nargs="+", default=[os.path.join("results", "04a_degradation_geometric.json"),
                                                       os.path.join("results", "04b_degradation_photometric.json")])
    ap.add_argument("--yolo", default=os.path.join("results", "06_yolo_degradation.json"))
    ap.add_argument("--out-prefix", default="results")
    a = ap.parse_args()

    C = summarize(load(a.classic)); Y = summarize(load([a.yolo]))
    n = next(iter(C.values()))["n"]

    lines = [f"Yanlış alarm / görüntü (FP) ve recall (R). Ortalama/en kötü: {n} bozulma düzeyi üzerinden; eşikler temiz kalibrasyonda sabit.\n",
             "| Hizalama | Norm. | Harita | Klasik FP temiz | Klasik FP ort. | Klasik FP en kötü | Klasik R ort. | Klasik R min | "
             "YOLO FP temiz | YOLO FP ort. | YOLO FP en kötü | YOLO R ort. | YOLO R min |",
             "| :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    rows = []
    for p in PREPS:
        for m in METHODS:
            c, y = C[(p, m)], Y[(p, m)]
            h, nm = FLAGS[p]; mp = "✓" if m == "S(x)" else "–"
            vals = [c["fp_clean"], c["fp_mean"], c["fp_max"], c["rc_mean"], c["rc_min"],
                    y["fp_clean"], y["fp_mean"], y["fp_max"], y["rc_mean"], y["rc_min"]]
            lines.append(f"| {h} | {nm} | {mp} | " + " | ".join(f"{v:.2f}" if i not in (3, 4, 8, 9) else f"{v:.3f}"
                                                              for i, v in enumerate(vals)) + " |")
            rows.append([p, m] + vals)
    open(a.out_prefix + "/08_factorial_summary.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    with open(a.out_prefix + "/08_factorial_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["on_isleme", "yontem", "klasik_fp_temiz", "klasik_fp_ort", "klasik_fp_max", "klasik_recall_ort",
                    "klasik_recall_min", "yolo_fp_temiz", "yolo_fp_ort", "yolo_fp_max", "yolo_recall_ort", "yolo_recall_min"])
        w.writerows(rows)
    print("\n".join(lines))

    # Grafik: 8 koşul, klasik vs YOLO
    NL = "\n"
    labels = [p.replace("+", "+" + NL) + NL + m for p in PREPS for m in METHODS]
    x = np.arange(len(labels)); w = 0.38
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    ax[0].bar(x - w / 2, [C[(p, m)]["fp_mean"] for p in PREPS for m in METHODS], w, label="Klasik", color="tab:blue")
    ax[0].bar(x + w / 2, [Y[(p, m)]["fp_mean"] for p in PREPS for m in METHODS], w, label="YOLO", color="tab:orange")
    ax[0].set_yscale("log"); ax[0].set_ylabel("Ortalama yanlış alarm / görüntü (log)"); ax[0].set_title("Bozulmalar üzerinde ortalama yanlış alarm")
    ax[1].bar(x - w / 2, [C[(p, m)]["rc_min"] for p in PREPS for m in METHODS], w, color="tab:blue")
    ax[1].bar(x + w / 2, [Y[(p, m)]["rc_min"] for p in PREPS for m in METHODS], w, color="tab:orange")
    ax[1].set_ylabel("En düşük recall"); ax[1].set_title("En kötü bozulmada recall"); ax[1].set_ylim(0, 1.2)
    for a_ in ax:
        a_.set_xticks(x); a_.set_xticklabels(labels, fontsize=8)
    ax[1].legend(handles=[plt.Rectangle((0, 0), 1, 1, color="tab:blue"), plt.Rectangle((0, 0), 1, 1, color="tab:orange")],
                 labels=["Klasik", "YOLO"], loc="upper right", ncol=2)
    fig.suptitle("Klasik hat ve YOLO: 8 koşul (hizalama × normalizasyon × S(x) haritası), DeepPCB")
    plt.tight_layout(); plt.savefig(a.out_prefix + "/09_classical_vs_yolo.png", dpi=130)
    print("kaydedildi:", a.out_prefix + "/09_classical_vs_yolo.png")


if __name__ == "__main__":
    main()
