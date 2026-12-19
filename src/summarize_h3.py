"""H3 özeti: sabit eşik, Sobel tabanlı S(x) ve bozulma tabanlı S_pert(x); 4 ön işleme koşulu.
Girdi: results/10a_h3_geometric.json, results/10b_h3_photometric.json
Çıktı: results/11_h3_summary.md ve .csv
Kullanım:  python src/summarize_h3.py
"""
import csv, json, os, sys
import numpy as np

pre = sys.argv[1] if len(sys.argv) > 1 else "results"
res = []
for f in ("10a_h3_geometric.json", "10b_h3_photometric.json"):
    res += json.load(open(os.path.join(pre, f)))["results"]
PREPS = ["ham", "hizalama", "norm", "hizalama+norm"]; METHODS = ["sabit", "S_sobel", "S_pert"]

lines = ["Yanlış alarm / görüntü (FP) ve recall (R); ortalama ve en kötü değerler 15 bozulma düzeyi üzerinden. Eşikler temiz kalibrasyonda sabit.\n",
         "| Ön işleme | Yöntem | FP temiz | FP ort. | FP en kötü | R temiz | R ort. | R min |", "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |"]
rows = []
for p in PREPS:
    for m in METHODS:
        rr = [r for r in res if r["on_isleme"] == p and r["yontem"] == m]
        cl = next(r for r in rr if r["bozulma"] == "temiz")
        dg = [r for r in rr if r["bozulma"] != "temiz"]
        fp = np.array([r["fp_per_img"] for r in dg]); rc = np.array([r["recall"] for r in dg])
        v = [cl["fp_per_img"], fp.mean(), fp.max(), cl["recall"], rc.mean(), rc.min()]
        lines.append(f"| {p} | {m} | " + " | ".join(f"{x:.2f}" if i < 3 else f"{x:.3f}" for i, x in enumerate(v)) + " |")
        rows.append([p, m] + v)
open(os.path.join(pre, "11_h3_summary.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
with open(os.path.join(pre, "11_h3_summary.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["on_isleme", "yontem", "fp_temiz", "fp_ort", "fp_max", "recall_temiz", "recall_ort", "recall_min"]); w.writerows(rows)
print("\n".join(lines))
