"""Bozulma tabanlı duyarlılık haritası S_pert(x) (H3, proje öneri formundaki tanım).

Kusursuz referans (şablon) görüntüsüne K rastgele bozulma uygulanır (kayma, dönme, parlaklık-kontrast, gölge);
bozulmuş şablon, algılama hattıyla AYNI ön işlemeden geçirilip şablonla karşılaştırılır. Şablonda kusur olmadığı için
ortaya çıkan her fark bir 'yanlış alarm adayıdır'. K farkın ortalaması, Gauss yumuşatma ve normalizasyonla
[0,1] aralığında S_pert(x) olur. Etiketli kusur verisi gerektirmez.

Not: S_pert her ön işleme koşulu (ham, hizalama, norm, hizalama+norm) için ayrı hesaplanır; çünkü her koşul farklı
sahte farklar üretir. Gürültü bozulması haritayı üretirken KULLANILMAZ (testte kullanılır: aile dışı kontrol).
"""
import os
import cv2
import numpy as np
import degrade
from eval_degraded import diffs_for, PREPS

KINDS = ["kayma_px", "donme_der", "parlaklik", "golge"]


def compute(tp, seed, K=8):
    rng = np.random.default_rng(seed)
    acc = {p: np.zeros(tp.shape, np.float32) for p in PREPS}
    for k in range(K):
        kind = KINDS[k % len(KINDS)]
        level = float(rng.choice(degrade.LEVELS[kind]))
        im = degrade.apply(tp, kind, level, int(rng.integers(1 << 30)))
        d, _ = diffs_for(im, tp)
        for p in PREPS:
            acc[p] += d[p]
    out = {}
    for p in PREPS:
        m = cv2.GaussianBlur(acc[p] / K, (7, 7), 1.5)
        out[p] = np.clip(m / (np.percentile(m, 99.5) + 1e-8), 0, 1).astype(np.float32)
    return out


def get(tp, name, K=8, cache_dir=os.path.join("data", "cache_spert")):
    """Önbellekli S_pert. name: görüntü adı (seed ondan türetilir)."""
    os.makedirs(cache_dir, exist_ok=True)
    f = os.path.join(cache_dir, f"{name}_K{K}.npz")
    if os.path.exists(f):
        z = np.load(f)
        return {p: z[p] for p in PREPS}
    seed = int(name.replace("_test.jpg", "")[-8:]) if name[:8].isdigit() else abs(hash(name)) % (1 << 30)
    out = compute(tp, seed, K)
    np.savez_compressed(f, **out)
    return out
