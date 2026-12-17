# 3D image scores
import numpy as np
from scipy import fft
from scipy import ndimage as ndi
from scipy.signal.windows import tukey
from skimage.filters import threshold_otsu
from skimage.metrics import structural_similarity


# correlation in frequency space
def spectral_pcc(target, prediction):
    if target.shape != prediction.shape or target.ndim != 3:
        raise ValueError("both images must be 3D and the same size")
    radius2 = np.zeros(target.shape, np.float32)
    window = np.ones_like(radius2)
    for i, n in enumerate(target.shape):
        dims = [1, 1, 1]
        dims[i] = n
        radius2 += (fft.fftfreq(n) * n).reshape(dims) ** 2
        window *= tukey(n, alpha=0.25).reshape(dims)
    bins = np.rint(np.sqrt(radius2)).astype(int).ravel()
    a, b = [
        fft.fftn((x - x.mean(dtype=np.float64)) * window).ravel()
        for x in (target, prediction)
    ]
    count = np.bincount(bins)
    power = np.bincount(bins, weights=abs(a) ** 2) / np.maximum(count, 1)
    # subtract the noise floor
    floor = power[int(len(power) * 0.8) :].mean()
    weights = np.maximum(power - floor, 0)
    weights[:3] = 0
    if not weights.any():
        return np.nan
    w = (weights / weights.max())[bins]
    norm = np.sqrt(np.sum(w * abs(a) ** 2) * np.sum(w * abs(b) ** 2))
    return np.clip(np.sum(w * (a * b.conj()).real) / norm, -1, 1) if norm else np.nan


# dice and iou
def overlap(a, b):
    if a.shape != b.shape:
        raise ValueError("the two masks are not the same size")
    intersection = np.count_nonzero(a & b)
    total = np.count_nonzero(a) + np.count_nonzero(b)
    if total == 0:
        return np.nan, np.nan
    return 2 * intersection / total, intersection / (total - intersection)


def segment(x, sigma=1.5):
    smooth = ndi.gaussian_filter(x.astype(np.float32), sigma)
    mask = smooth > threshold_otsu(smooth)
    labels, _ = ndi.label(mask)
    # drop small objects
    keep = np.bincount(labels.ravel()) >= 500
    keep[0] = False
    return keep[labels]


def compare(real, virtual, span):
    a, b = real.astype("float32"), virtual.astype("float32")
    rmse = np.mean((a - b) ** 2, dtype=np.float64) ** 0.5
    dice, iou = overlap(segment(a), segment(b))
    return dict(
        psnr=20 * np.log10(span / rmse) if rmse else np.inf,
        ssim=structural_similarity(a, b, data_range=span),
        nrmse=rmse / span,
        pcc=np.corrcoef(a.ravel(), b.ravel())[0, 1],
        spcc=spectral_pcc(a, b),
        dice=dice,
        iou=iou,
        raw_mean=a.mean(),
        contrast=np.percentile(a, 99) - np.median(a),
        pred_contrast=np.percentile(b, 99) - np.median(b),
    )


def alignment(phase, real):
    # check only, nothing moves
    a, b = [
        ndi.gaussian_filter(v.mean(0), 3)[::4, ::4].astype(float) for v in (phase, real)
    ]

    def correlation(y, x):
        left = a[8:-8, 8:-8].ravel()
        right = b[8 + y : 88 + y, 8 + x : 88 + x].ravel()
        return np.corrcoef(left, right)[0, 1]

    peak, y, x = max(
        (correlation(y, x), y, x) for y in range(-8, 9) for x in range(-8, 9)
    )
    return dict(
        xy_pcc=correlation(0, 0),
        peak_pcc=peak,
        dy_px=y * 4,
        dx_px=x * 4,
        boundary=max(abs(y), abs(x)) == 8,
    )
