"""Ortak fonksiyonlar: yükleme, hizalama, normalizasyon, hassasiyet haritası, değerlendirme.

sensitivity_map.py içindeki tek çiftlik hattın modüler hâli. Mantık aynıdır:
SIFT + RANSAC hizalama -> bölgesel aydınlatma normalizasyonu -> histogram eşleme -> mutlak fark.
"""
import os
import cv2
import numpy as np

DATA_ROOT = os.path.join("data", "DeepPCB", "PCBData")
KERNEL = np.ones((3, 3), np.uint8)


def histogram_matching(source, reference):
    s_hist = cv2.calcHist([source], [0], None, [256], [0, 256])
    r_hist = cv2.calcHist([reference], [0], None, [256], [0, 256])
    s_cdf = np.cumsum(s_hist).ravel(); s_cdf /= s_cdf[-1]
    r_cdf = np.cumsum(r_hist).ravel(); r_cdf /= r_cdf[-1]
    lut = np.interp(s_cdf, r_cdf, np.arange(256)).astype(np.uint8)
    return cv2.LUT(source, lut)


def list_pairs(split="test"):
    """test.txt / trainval.txt satırlarından (test_img, temp_img, annot) yolları üretir."""
    with open(os.path.join(DATA_ROOT, f"{split}.txt")) as f:
        for line in f:
            img_rel, ann_rel = line.split()
            base = os.path.join(DATA_ROOT, img_rel[:-4])
            yield base + "_test.jpg", base + "_temp.jpg", os.path.join(DATA_ROOT, ann_rel)


def load_gt(annot_path):
    boxes = []
    with open(annot_path) as f:
        for line in f:
            v = list(map(int, line.split()))
            if len(v) == 5:
                boxes.append(tuple(v))
    return boxes


def align(img_test, img_temp):
    """SIFT + Lowe oran testi + RANSAC (kısmi afin). Başarısızsa None döner."""
    sift = cv2.SIFT_create(nfeatures=5000)
    kp1, d1 = sift.detectAndCompute(img_test, None)
    kp2, d2 = sift.detectAndCompute(img_temp, None)
    if d1 is None or d2 is None:
        return None
    good = [m for p in cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
            if len(p) == 2 for m, n in [p] if m.distance < 0.75 * n.distance]
    if len(good) < 4:
        return None
    src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if M is None:
        return None
    h, w = img_temp.shape
    return cv2.warpAffine(img_test, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def normalize_illumination(img, ref):
    f = img.astype(np.float32)
    f = cv2.divide(f, cv2.GaussianBlur(f, (31, 31), 0) + 1e-5)
    f = cv2.normalize(f, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return histogram_matching(f, ref)


def diff_map(img_test, img_temp, do_align=True, do_norm=True):
    x = img_test
    if do_align:
        a = align(img_test, img_temp)
        if a is None:
            return None
        x = a
    if do_norm:
        x = normalize_illumination(x, img_temp)
    return cv2.absdiff(x, img_temp).astype(np.float32)


def sensitivity_map(img_temp):
    """S(x): şablonun Sobel gradyan büyüklüğü (Gauss yayılımlı, [0,1])."""
    gx = cv2.Sobel(img_temp, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img_temp, cv2.CV_32F, 0, 1, ksize=3)
    g = cv2.GaussianBlur(np.sqrt(gx ** 2 + gy ** 2), (7, 7), 1.5)
    return g / (g.max() + 1e-8)


def count_detections(diff, thr, gt_boxes, min_area=5):
    """Eşiği uygula, açma yap, bağlı bileşenleri say. (tp, fp, n_gt) döner.
    thr skaler (sabit eşik) ya da T(x) haritası (bölgesel eşik) olabilir."""
    pred = (diff > thr).astype(np.uint8) * 255
    pred = cv2.morphologyEx(pred, cv2.MORPH_OPEN, KERNEL)
    n, _, stats, _ = cv2.connectedComponentsWithStats(pred)
    hit, fp = set(), 0
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            continue
        x, y, w, h = stats[i, :4]
        matched = False
        for k, (gx1, gy1, gx2, gy2, _) in enumerate(gt_boxes):
            if max(x, gx1) < min(x + w, gx2) and max(y, gy1) < min(y + h, gy2):
                hit.add(k); matched = True
        if not matched:
            fp += 1
    return len(hit), fp, len(gt_boxes)
