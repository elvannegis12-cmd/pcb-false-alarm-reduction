"""Kontrollü bozulma üreteci (H2).

Her fonksiyon uint8 gri görüntü alır, bozulmuş uint8 görüntü döndürür.
Rastgele yönler/eksenler seed'li Generator ile üretilir -> tekrarlanabilir.
Bozulma, hizalamadan ÖNCE test görüntüsüne uygulanır.

Not: gamma düzeltmesi denendi ancak DeepPCB görüntülerinin çoğu pikseli 0 veya 255 olduğundan
(medyan 255) gamma neredeyse hiçbir şeyi değiştirmiyor (ort. mutlak fark < 1). Bu yüzden
bozulma kümesinden çıkarıldı; yerine Gauss gürültüsü kullanıldı. gamma() işlevi referans için duruyor.
"""
import cv2
import numpy as np

# Bozulma türü -> 3 şiddet düzeyi
LEVELS = {
    "kayma_px":   [0.5, 1.0, 2.0],       # öteleme büyüklüğü (piksel)
    "donme_der":  [0.25, 0.5, 1.0],      # derece, görüntü merkezi etrafında
    "parlaklik":  [0.9, 0.8, 0.7],       # çarpan (g) ve +ofset: out = g*img + (1-g)*100 -> kontrast ve parlaklık birlikte düşer
    "gurultu":    [3.0, 6.0, 10.0],      # Gauss gürültüsü std (kamera/algılayıcı gürültüsü)
    "golge":      [0.10, 0.20, 0.30],    # doğrusal gradyanlı çarpımsal gölge (uçta 1-s)
}


def _clip(x):
    return np.clip(x, 0, 255).astype(np.uint8)


def kayma_px(img, s, rng):
    th = rng.uniform(0, 2 * np.pi)
    M = np.float32([[1, 0, s * np.cos(th)], [0, 1, s * np.sin(th)]])
    h, w = img.shape
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def donme_der(img, deg, rng):
    h, w = img.shape
    sign = rng.choice([-1, 1])
    M = cv2.getRotationMatrix2D((w / 2, h / 2), sign * deg, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def parlaklik(img, g, rng):
    return _clip(g * img.astype(np.float32) + (1 - g) * 100.0)


def gamma(img, gm, rng):
    lut = (255.0 * (np.arange(256) / 255.0) ** gm).astype(np.uint8)
    return cv2.LUT(img, lut)


def gurultu(img, sigma, rng):
    n = rng.normal(0.0, sigma, img.shape).astype(np.float32)
    return _clip(img.astype(np.float32) + n)


def golge(img, s, rng):
    h, w = img.shape
    th = rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    proj = (xx - w / 2) * np.cos(th) + (yy - h / 2) * np.sin(th)
    t = (proj - proj.min()) / (proj.max() - proj.min() + 1e-8)   # 0..1
    return _clip(img.astype(np.float32) * (1.0 - s * t))


FUNCS = {"kayma_px": kayma_px, "donme_der": donme_der, "parlaklik": parlaklik,
         "gurultu": gurultu, "golge": golge}


def apply(img, kind, level, seed):
    """kind='temiz' ise görüntüyü değiştirmez."""
    if kind == "temiz":
        return img
    return FUNCS[kind](img, level, np.random.default_rng(seed))
