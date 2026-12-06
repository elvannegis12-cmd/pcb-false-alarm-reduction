import os
import glob
import cv2
import numpy as np
import matplotlib.pyplot as plt

# DeepPCB veri yolu
DATA_DIR = os.path.join("data", "DeepPCB", "PCBData")
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# Tüm şablon (_temp.jpg) görüntülerini bul
temp_images = sorted(glob.glob(os.path.join(DATA_DIR, "**", "*_temp.jpg"), recursive=True))
print(f"Toplam bulunan sablon (template) goruntu sayisi: {len(temp_images)}")

if len(temp_images) == 0:
    print("HATA: Goruntu bulunamadi! Klasor yolunu kontrol edin:", os.path.abspath(DATA_DIR))
    exit(1)

# İlk örnek çifti ve etiket dosyasını yükle
sample_temp_path = temp_images[0]
sample_test_path = sample_temp_path.replace("_temp.jpg", "_test.jpg")

# DeepPCB'de etiketler genellikle aynı gruptaki _not klasöründe bulunur
parts = sample_temp_path.split(os.sep)
# Örn: data/DeepPCB/PCBData/group00041/00041/00041000_temp.jpg -> .../00041_not/00041000.txt
group_sub = parts[-2]
base_id = os.path.basename(sample_temp_path).replace("_temp.jpg", "")
annot_path = os.path.join(os.path.dirname(os.path.dirname(sample_temp_path)), f"{group_sub}_not", f"{base_id}.txt")

img_temp = cv2.imread(sample_temp_path, cv2.IMREAD_GRAYSCALE)
img_test = cv2.imread(sample_test_path, cv2.IMREAD_GRAYSCALE)

print(f"Ornek ID: {base_id}")
print(f"Goruntu Boyutu: {img_temp.shape}")
print(f"Etiket Dosyasi Mevcut mu?: {os.path.exists(annot_path)}")

# Kusur kutularını (Ground Truth) oku ve çiz
DEFECT_NAMES = {
    1: "Open (Acik Devre)",
    2: "Short (Kisa Devre)",
    3: "Mousebite (Fare Isirigi)",
    4: "Spur (Mahmuz)",
    5: "Copper (Fazla Bakir)",
    6: "Pin-hole (Igne Deligi)"
}

img_gt = cv2.cvtColor(img_test, cv2.COLOR_GRAY2RGB)
if os.path.exists(annot_path):
    with open(annot_path, "r") as f:
        for line in f:
            vals = list(map(int, line.strip().split()))
            if len(vals) == 5:
                x1, y1, x2, y2, cls_id = vals
                cv2.rectangle(img_gt, (x1, y1), (x2, y2), (255, 0, 0), 2)
                print(f"  - Kusur: {DEFECT_NAMES.get(cls_id, cls_id)} | Konum: ({x1},{y1})-({x2},{y2})")

# Mutlak Fark ve Klasik Otsu Eşikleme (Baseline)
diff = cv2.absdiff(img_temp, img_test)
_, otsu_mask = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

# Görselleştir ve kaydet
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
axes[0].imshow(img_temp, cmap="gray")
axes[0].set_title("1. Sablon (Template)")

axes[1].imshow(img_gt)
axes[1].set_title("2. Test + Gercek Kusurlar")

axes[2].imshow(diff, cmap="hot")
axes[2].set_title("3. Mutlak Fark |I_test - I_temp|")

axes[3].imshow(otsu_mask, cmap="gray")
axes[3].set_title("4. Klasik Otsu Esikleme")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
out_path = os.path.join(RESULTS_DIR, "01_sample_check.png")
plt.savefig(out_path, dpi=150)
print(f"Ilk test ciktisi kaydedildi: {out_path}")