"""04a/04b JSON sonuçlarından yanlış alarm ve recall – bozulma şiddeti eğrilerini çizer."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = []
for f in ("04a_degradation_geometric.json", "04b_degradation_photometric.json"):
    R += json.load(open(os.path.join("results", f)))["results"]

KINDS = ["kayma_px", "donme_der", "parlaklik", "gurultu", "golge"]
TITLES = {"kayma_px": "Kayma (px)", "donme_der": "Dönme (°)", "parlaklik": "Parlaklık/kontrast çarpanı",
          "gurultu": "Gauss gürültüsü (σ)", "golge": "Gradyanlı gölge"}
LINES = [("ham", "sabit", "Ham + sabit eşik", "tab:red", "o"),
         ("hizalama+norm", "sabit", "Hizalama+norm + sabit eşik", "tab:blue", "s"),
         ("hizalama+norm", "S(x)", "Hizalama+norm + S(x)", "tab:green", "^")]

fig, axes = plt.subplots(2, 5, figsize=(20, 7))
for j, k in enumerate(KINDS):
    levels = sorted({x["seviye"] for x in R if x["bozulma"] == k}, key=lambda v: abs(v - 1) if k == "parlaklik" else v)
    xs = ["temiz"] + [str(l) for l in levels]
    for p, m, lab, c, mk in LINES:
        rows = [next(x for x in R if x["bozulma"] == "temiz" and x["on_isleme"] == p and x["yontem"] == m)]
        rows += [next(x for x in R if x["bozulma"] == k and x["seviye"] == l and x["on_isleme"] == p and x["yontem"] == m) for l in levels]
        axes[0, j].plot(xs, [r["fp_per_img"] for r in rows], marker=mk, color=c, label=lab)
        axes[1, j].plot(xs, [r["recall"] for r in rows], marker=mk, color=c)
    axes[0, j].set_title(TITLES[k]); axes[0, j].set_yscale("log")
    axes[1, j].set_ylim(0.85, 1.01); axes[1, j].set_xlabel("şiddet")
axes[0, 0].set_ylabel("Yanlış alarm / görüntü (log)"); axes[1, 0].set_ylabel("Recall")
axes[0, 0].legend(fontsize=8)
fig.suptitle("Klasik hat: bozulma şiddetine göre yanlış alarm ve recall (eşikler temiz kalibrasyonda sabitlendi)")
plt.tight_layout()
plt.savefig(os.path.join("results", "05_degradation_curves.png"), dpi=130)
print("kaydedildi")
