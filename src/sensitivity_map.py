import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

def histogram_matching(source, reference):
    source_hist = cv2.calcHist([source], [0], None, [256], [0, 256])
    reference_hist = cv2.calcHist([reference], [0], None, [256], [0, 256])

    source_cdf = np.cumsum(source_hist).ravel()
    reference_cdf = np.cumsum(reference_hist).ravel()

    source_cdf = source_cdf / source_cdf[-1]
    reference_cdf = reference_cdf / reference_cdf[-1]

    lookup_table = np.interp(
        source_cdf,
        reference_cdf,
        np.arange(256)
    ).astype(np.uint8)

    return cv2.LUT(source, lookup_table)

# 1. Örnek görüntüyü ve etiketleri yükle
DATA_DIR = os.path.join("data", "DeepPCB", "PCBData", "group00041")
img_temp = cv2.imread(os.path.join(DATA_DIR, "00041", "00041000_temp.jpg"), cv2.IMREAD_GRAYSCALE)
img_test = cv2.imread(os.path.join(DATA_DIR, "00041", "00041000_test.jpg"), cv2.IMREAD_GRAYSCALE)
annot_path = os.path.join(DATA_DIR, "00041_not", "00041000.txt")

# Ground Truth maskesi oluştur
gt_boxes = []
gt_mask = np.zeros_like(img_temp)
with open(annot_path, "r") as f:
    for line in f:
        vals = list(map(int, line.strip().split()))
        if len(vals) == 5:
            x1, y1, x2, y2, cls_id = vals
            gt_boxes.append((x1, y1, x2, y2, cls_id))
            gt_mask[y1:y2, x1:x2] = 255


# 2. SIFT / ORB + RANSAC ile Görüntü Hizalama

def align_images(img_test, img_temp):

    # Önce SIFT deneyelim
    if hasattr(cv2, "SIFT_create"):
        detector = cv2.SIFT_create(nfeatures=5000)
        norm_type = cv2.NORM_L2
        ratio = 0.75
        method_name = "SIFT"

    else:
        detector = cv2.ORB_create(nfeatures=5000)
        norm_type = cv2.NORM_HAMMING
        ratio = 0.80
        method_name = "ORB"

    # Anahtar noktaları ve tanımlayıcıları bul
    kp_test, des_test = detector.detectAndCompute(img_test, None)
    kp_temp, des_temp = detector.detectAndCompute(img_temp, None)

    if des_test is None or des_temp is None:
        raise ValueError("Görüntülerde yeterli özellik bulunamadı.")

    # Özellik eşleştirme
    matcher = cv2.BFMatcher(norm_type)
    matches = matcher.knnMatch(des_test, des_temp, k=2)

    # Lowe Ratio Test
    good_matches = []

    for pair in matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < ratio * n.distance:
                good_matches.append(m)

    print("Kullanılan yöntem:", method_name)
    print("Bulunan eşleşme sayısı:", len(good_matches))

    if len(good_matches) < 4:
        raise ValueError("RANSAC için yeterli eşleşme bulunamadı.")

    # Test görüntüsünden şablona dönüşüm
    src_pts = np.float32(
        [kp_test[m.queryIdx].pt for m in good_matches]
    ).reshape(-1, 1, 2)

    dst_pts = np.float32(
        [kp_temp[m.trainIdx].pt for m in good_matches]
    ).reshape(-1, 1, 2)

    # RANSAC ile geometrik dönüşümü hesapla
    M, inliers = cv2.estimateAffinePartial2D(
        src_pts,
        dst_pts,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0
    )

    if M is None:
        raise ValueError("RANSAC hizalama başarısız.")

    inlier_count = int(inliers.sum())

    print("RANSAC başarılı eşleşmeler:", inlier_count)

    # Test görüntüsünü şablon boyutuna hizala
    rows, cols = img_temp.shape

    aligned = cv2.warpAffine(
        img_test,
        M,
        (cols, rows),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE
    )

    return aligned, M



# Hizalamayı gerçekleştir
img_test_aligned, transform_matrix = align_images(
    img_test, img_temp
)

print("Görüntü hizalama tamamlandı.")

# Hizalanmış görüntünün aydınlatmasını normalize et
img_test_aligned = cv2.divide(
    img_test_aligned.astype(np.float32),
    cv2.GaussianBlur(img_test_aligned.astype(np.float32), (31, 31), 0) + 1e-5
)
img_test_aligned = cv2.normalize(
    img_test_aligned, None, 0, 255, cv2.NORM_MINMAX
).astype(np.uint8)

# Histogram eşleştirme
img_test_aligned = histogram_matching(img_test_aligned, img_temp)

# Mutlak fark haritası |I_test_shifted - I_temp|
diff_map = cv2.absdiff(img_test_aligned, img_temp).astype(np.float32)

# 3. Hassasiyet Haritası S(x) Oluşturma (Şablon görüntüsü üzerinden)
# Sobel gradyan büyüklüğü
gx = cv2.Sobel(img_temp, cv2.CV_32F, 1, 0, ksize=3)
gy = cv2.Sobel(img_temp, cv2.CV_32F, 0, 1, ksize=3)
grad_mag = np.sqrt(gx**2 + gy**2)

# Kenar bandını genişletmek için hafif Gauss yayılımı ve [0, 1] normalizasyonu
grad_smooth = cv2.GaussianBlur(grad_mag, (7, 7), 1.5)
S_map = grad_smooth / (np.max(grad_smooth) + 1e-8)

# 4. Yöntem A: Klasik Sabit Eşikleme (Baseline)
T_base = 45.0
baseline_pred = (diff_map > T_base).astype(np.uint8) * 255

# 5. Yöntem B: Hassasiyet Haritası Tabanlı Bölgesel Eşikleme T(x) = T_base + alpha * S(x)
alpha = 500.0

print("Hassasiyet haritası min:", np.min(S_map))
print("Hassasiyet haritası max:", np.max(S_map))
print("Hassasiyet haritası ortalama:", np.mean(S_map))

T_adaptive = T_base + alpha * S_map
proposed_pred = (diff_map > T_adaptive).astype(np.uint8) * 255

# Morfolojik gürültü temizliği (3x3 opening)
kernel = np.ones((3, 3), np.uint8)
baseline_clean = cv2.morphologyEx(baseline_pred, cv2.MORPH_OPEN, kernel)
proposed_clean = cv2.morphologyEx(proposed_pred, cv2.MORPH_OPEN, kernel)

# 6. Bağlı Bileşen (Connected Components) Bazlı FP / TP Değerlendirmesi
def evaluate_detections(pred_mask, gt_boxes):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(pred_mask)
    detected_gt = set()
    fp_count = 0
    
    for i in range(1, num_labels):  # 0 arka plan
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 5:  # Çok küçük tek piksellik gürültüyü sayma
            continue
        x, y, w, h, _ = stats[i]
        bx1, by1, bx2, by2 = x, y, x + w, y + h
        
        matched = False
        for idx, (gx1, gy1, gx2, gy2, _) in enumerate(gt_boxes):
            # Kesişim kontrolü (IoU > 0)
            ix1 = max(bx1, gx1)
            iy1 = max(by1, gy1)
            ix2 = min(bx2, gx2)
            iy2 = min(by2, gy2)
            if ix1 < ix2 and iy1 < iy2:
                detected_gt.add(idx)
                matched = True
        if not matched:
            fp_count += 1
            
    tp = len(detected_gt)
    fn = len(gt_boxes) - tp
    precision = tp / (tp + fp_count + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    return tp, fp_count, fn, precision, recall, f1


# 7. %95 Recall koşulunda eşik optimizasyonu

baseline_candidates = []
proposed_candidates = []

for threshold in range(10, 101):

    # Klasik yöntem
    baseline_pred_test = (diff_map > threshold).astype(np.uint8) * 255
    baseline_test_clean = cv2.morphologyEx(
        baseline_pred_test, cv2.MORPH_OPEN, kernel
    )

    b_metrics = evaluate_detections(baseline_test_clean, gt_boxes)

    if b_metrics[4] >= 0.95:
        baseline_candidates.append(
            (b_metrics[1], threshold, baseline_test_clean, b_metrics)
        )

    # Önerilen S(x) yöntemi
    adaptive_threshold_test = threshold + alpha * S_map
    proposed_pred_test = (
        diff_map > adaptive_threshold_test
    ).astype(np.uint8) * 255

    proposed_test_clean = cv2.morphologyEx(
        proposed_pred_test, cv2.MORPH_OPEN, kernel
    )

    p_metrics = evaluate_detections(proposed_test_clean, gt_boxes)

    if p_metrics[4] >= 0.95:
        proposed_candidates.append(
            (p_metrics[1], threshold, proposed_test_clean, p_metrics)
        )

# En az sahte alarm üreten eşikleri seç
if not baseline_candidates or not proposed_candidates:
    raise RuntimeError("En az %95 recall sağlayan eşik bulunamadı.")

best_baseline = min(baseline_candidates, key=lambda x: (x[0], x[1]))
best_proposed = min(proposed_candidates, key=lambda x: (x[0], x[1]))

b_fp, best_b_threshold, baseline_clean, b_metrics = best_baseline
p_fp, best_p_threshold, proposed_clean, p_metrics = best_proposed

b_tp, b_fp, b_fn, b_prec, b_rec, b_f1 = b_metrics
p_tp, p_fp, p_fn, p_prec, p_rec, p_f1 = p_metrics

print("=== %95 RECALL KOSULUNDA KARSILASTIRMA ===")
print("Klasik yöntem seçilen eşik:", best_b_threshold)
print("Önerilen yöntem seçilen eşik:", best_p_threshold)

print(f"[Klasik] TP: {b_tp} | FP: {b_fp} | Recall: {b_rec:.3f} | F1: {b_f1:.3f}")
print(f"[S(x)]   TP: {p_tp} | FP: {p_fp} | Recall: {p_rec:.3f} | F1: {p_f1:.3f}")


print("=== KARSILASTIRMA SONUCLARI (Sub-pixel Kayma Altinda) ===")
print(f"Gercek Kusur Sayisi (GT): {len(gt_boxes)}")
print(f"[Klasik Sabit Esikleme]   TP: {b_tp} | Sahte Alarm (FP): {b_fp} | Precision: {b_prec:.3f} | Recall: {b_rec:.3f} | F1: {b_f1:.3f}")
print(f"[Onerilen S(x) Yontemi]   TP: {p_tp} | Sahte Alarm (FP): {p_fp} | Precision: {p_prec:.3f} | Recall: {p_rec:.3f} | F1: {p_f1:.3f}")

# 7. Görselleştirme
fig, axes = plt.subplots(2, 3, figsize=(15, 9))

axes[0, 0].imshow(img_temp, cmap="gray")
axes[0, 0].set_title("1. Sablon Goruntusu (Template)")

axes[0, 1].imshow(diff_map, cmap="hot")
axes[0, 1].set_title("2. Sub-pixel Kaymali Fark Haritasi")

axes[0, 2].imshow(S_map, cmap="jet")
axes[0, 2].set_title("3. Hassasiyet Haritasi S(x)")

axes[1, 0].imshow(baseline_clean, cmap="gray")
axes[1, 0].set_title(f"4. Klasik Esikleme (FP: {b_fp}, F1: {b_f1:.2f})")

axes[1, 1].imshow(proposed_clean, cmap="gray")
axes[1, 1].set_title(f"5. Onerilen S(x) Yontemi (FP: {p_fp}, F1: {p_f1:.2f})")

# Ground truth kutuları ile önerilen yöntemin üst üste bindirilmesi
overlay = cv2.cvtColor(img_test_aligned, cv2.COLOR_GRAY2RGB)
overlay[proposed_clean > 0] = [0, 255, 0]  # Tespit edilen kusurlar yeşil
for (gx1, gy1, gx2, gy2, _) in gt_boxes:
    cv2.rectangle(overlay, (gx1, gy1), (gx2, gy2), (255, 0, 0), 2)  # Gerçek kutular kırmızı
axes[1, 2].imshow(overlay)
axes[1, 2].set_title("6. Sonuc (Kirmizi: GT, Yesil: Tespit)")

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()
out_path = os.path.join("results", "02_sensitivity_comparison.png")
plt.savefig(out_path, dpi=150)
print(f"Karsilastirma gorseli kaydedildi: {out_path}")