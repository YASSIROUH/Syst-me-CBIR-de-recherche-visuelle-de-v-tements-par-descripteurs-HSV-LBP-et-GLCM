"""
Module de prétraitement d'image et d'extraction de caractéristiques (CBIR).

Ce module extrait deux familles complémentaires de descripteurs visuels :
1. Couleur : Histogramme 3D dans l'espace HSV (8 x 12 x 3 = 288 dimensions).
2. Texture : Combinaison de LBP (Local Binary Patterns, 26 bins) et de
   descripteurs de Haralick issus de la GLCM (5 propriétés moyennées sur 4 angles).

Retourne à la fois les vecteurs séparés (`hist_hsv`, `texture_vec`) et le vecteur
global concaténé et normalisé (`global_vec`), de dimension totale 319.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageOps

try:
    from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

    _HAS_SKIMAGE = True
except ImportError:
    _HAS_SKIMAGE = False

# Types d'entrée acceptés pour une image
ImageInput = Union[str, Path, bytes, np.ndarray, Image.Image]

# Hyperparamètres de prétraitement et d'extraction
IMAGE_SIZE: Tuple[int, int] = (256, 256)
HSV_BINS: Tuple[int, int, int] = (8, 12, 3)  # 288 dimensions
HSV_RANGES: list[int] = [0, 180, 0, 256, 0, 256]

LBP_POINTS: int = 24
LBP_RADIUS: int = 3
LBP_METHOD: str = "uniform"
LBP_BINS: int = LBP_POINTS + 2  # 26 bins pour la méthode "uniform"

GLCM_DISTANCES: list[int] = [1]
GLCM_ANGLES: list[float] = [0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
GLCM_LEVELS: int = 32  # Quantification en 32 niveaux pour robustesse et rapidité
GLCM_PROPERTIES: Tuple[str, ...] = (
    "contrast",
    "dissimilarity",
    "homogeneity",
    "energy",
    "correlation",
)


def load_image_bgr(image_path_or_array: ImageInput) -> np.ndarray:
    """
    Charge une image depuis un chemin, des octets, une image PIL ou un tableau NumPy,
    et la retourne au format BGR (`uint8`, 3 canaux) compatible OpenCV.

    Parameters
    ----------
    image_path_or_array : ImageInput
        Chemin vers le fichier image, flux binaire, objet `PIL.Image` ou `np.ndarray`.

    Returns
    -------
    np.ndarray
        Image chargée au format BGR `(H, W, 3)` en `uint8`.

    Raises
    ------
    FileNotFoundError
        Si le chemin fourni n'existe pas.
    ValueError
        Si l'image est corrompue, vide ou d'un format non pris en charge.
    """
    if isinstance(image_path_or_array, (str, Path)):
        path = Path(image_path_or_array)
        if not path.is_file():
            raise FileNotFoundError(f"Fichier image introuvable : {path}")
        try:
            # Lecture compatible avec les chemins Unicode / espaces sous Windows
            raw_bytes = np.fromfile(str(path), dtype=np.uint8)
            img_bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
        except Exception as exc:
            raise ValueError(f"Impossible de lire le fichier image {path} : {exc}") from exc

        if img_bgr is None or img_bgr.size == 0:
            # Repli via Pillow si OpenCV échoue sur certains formats (ex: WebP/EXIF)
            try:
                with Image.open(path) as pil_img:
                    pil_rgb = ImageOps.exif_transpose(pil_img).convert("RGB")
                    img_bgr = cv2.cvtColor(np.asarray(pil_rgb), cv2.COLOR_RGB2BGR)
            except Exception as exc:
                raise ValueError(f"Image corrompue ou illisible : {path}") from exc
        return img_bgr

    if isinstance(image_path_or_array, (bytes, bytearray)):
        try:
            with Image.open(io.BytesIO(image_path_or_array)) as pil_img:
                pil_rgb = ImageOps.exif_transpose(pil_img).convert("RGB")
                return cv2.cvtColor(np.asarray(pil_rgb), cv2.COLOR_RGB2BGR)
        except Exception as exc:
            raise ValueError(f"Impossible de décoder les octets de l'image : {exc}") from exc

    if isinstance(image_path_or_array, Image.Image):
        pil_rgb = ImageOps.exif_transpose(image_path_or_array).convert("RGB")
        return cv2.cvtColor(np.asarray(pil_rgb), cv2.COLOR_RGB2BGR)

    if isinstance(image_path_or_array, np.ndarray):
        arr = image_path_or_array
        if arr.size == 0:
            raise ValueError("Le tableau NumPy d'image fourni est vide.")
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        elif arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Dimensions d'image non prises en charge : {arr.shape}")
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return arr.copy()

    raise TypeError(f"Type d'entrée non pris en charge : {type(image_path_or_array)!r}")


def preprocess_image(
    image_path_or_array: ImageInput,
    size: Tuple[int, int] = IMAGE_SIZE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Charge, redimensionne l'image à `256x256` et produit les versions BGR, HSV et Grayscale.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        `(img_bgr, img_hsv, img_gray)` redimensionnées à `size`.
    """
    img_bgr = load_image_bgr(image_path_or_array)
    img_resized = cv2.resize(img_bgr, size, interpolation=cv2.INTER_AREA)
    img_hsv = cv2.cvtColor(img_resized, cv2.COLOR_BGR2HSV)
    img_gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    return img_resized, img_hsv, img_gray


def extract_hsv_histogram(img_hsv: np.ndarray) -> np.ndarray:
    """
    Calcule l'histogramme 3D HSV (8 x 12 x 3 = 288 bins), le normalise en L1
    (distribution de probabilité adaptée à la distance de Bhattacharyya)
    puis l'aplatit en vecteur 1D `float32`.
    """
    hist = cv2.calcHist(
        [img_hsv],
        channels=[0, 1, 2],
        mask=None,
        histSize=list(HSV_BINS),
        ranges=HSV_RANGES,
    )
    cv2.normalize(hist, hist, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)
    return hist.flatten().astype(np.float32)


def _lbp_uniform_numpy(img_gray: np.ndarray, points: int, radius: int) -> np.ndarray:
    """
    Implémentation vectorisée en NumPy pur du LBP uniforme (`method='uniform'`),
    mathématiquement équivalente à `skimage.feature.local_binary_pattern`,
    utilisée en repli si `scikit-image` n'est pas installé (ex: Python 3.15).
    """
    h, w = img_gray.shape
    img = img_gray.astype(np.float32)
    # Rembourrage à zéro pour correspondre au comportement par défaut de scikit-image
    pad = radius + 1
    padded = np.pad(img, pad_width=pad, mode="constant", constant_values=0.0)

    angles = 2.0 * np.pi * np.arange(points, dtype=np.float64) / float(points)
    dr = -radius * np.sin(angles)
    dc = radius * np.cos(angles)

    ones_count = np.zeros((h, w), dtype=np.int16)
    transitions = np.zeros((h, w), dtype=np.int16)
    first_bit: np.ndarray | None = None
    prev_bit: np.ndarray | None = None

    for p in range(points):
        dy = float(dr[p])
        dx = float(dc[p])
        sy = pad + int(np.floor(dy))
        sx = pad + int(np.floor(dx))
        fy = np.float32(dy - np.floor(dy))
        fx = np.float32(dx - np.floor(dx))

        w00 = (np.float32(1.0) - fy) * (np.float32(1.0) - fx)
        w01 = (np.float32(1.0) - fy) * fx
        w10 = fy * (np.float32(1.0) - fx)
        w11 = fy * fx

        # Interpolation bilinéaire par tranches contiguës (rapide et exacte)
        sampled = (
            w00 * padded[sy : sy + h, sx : sx + w]
            + w01 * padded[sy : sy + h, sx + 1 : sx + 1 + w]
            + w10 * padded[sy + 1 : sy + 1 + h, sx : sx + w]
            + w11 * padded[sy + 1 : sy + 1 + h, sx + 1 : sx + 1 + w]
        )

        bit = (sampled >= img).astype(np.int16)
        ones_count += bit
        if prev_bit is None:
            first_bit = bit
        else:
            transitions += np.abs(bit - prev_bit)
        prev_bit = bit

    assert first_bit is not None and prev_bit is not None
    transitions += np.abs(first_bit - prev_bit)

    # Motifs uniformes (<= 2 transitions) -> nombre de bits à 1 ; sinon bin non-uniforme (P + 1)
    return np.where(transitions <= 2, ones_count, points + 1)


def extract_lbp_histogram(img_gray: np.ndarray) -> np.ndarray:
    """
    Extrait l'histogramme LBP (Local Binary Patterns) uniforme avec `P=24`, `R=3`
    (26 bins normalisés en L1).
    """
    if _HAS_SKIMAGE:
        lbp = local_binary_pattern(
            img_gray,
            P=LBP_POINTS,
            R=LBP_RADIUS,
            method=LBP_METHOD,
        )
    else:
        lbp = _lbp_uniform_numpy(img_gray, points=LBP_POINTS, radius=LBP_RADIUS)

    hist, _ = np.histogram(
        lbp.ravel(),
        bins=LBP_BINS,
        range=(0, LBP_BINS),
    )
    hist = hist.astype(np.float32)
    hist /= float(hist.sum()) + 1e-7
    return hist


def _glcm_props_numpy(
    quantized: np.ndarray,
    levels: int,
    angles: list[float],
) -> Dict[str, float]:
    """
    Implémentation vectorisée en NumPy pur de la matrice GLCM symétrique/normalisée
    et des 5 propriétés de Haralick (`contrast`, `dissimilarity`, `homogeneity`,
    `energy`, `correlation`), équivalente à `skimage.feature.graycomatrix/graycoprops`.
    """
    h, w = quantized.shape
    q = quantized.astype(np.int32)
    i_idx, j_idx = np.ogrid[0:levels, 0:levels]
    diff = i_idx - j_idx
    diff_sq = (diff * diff).astype(np.float64)
    abs_diff = np.abs(diff).astype(np.float64)
    inv_homog = 1.0 / (1.0 + diff_sq)

    acc: Dict[str, list[float]] = {prop: [] for prop in GLCM_PROPERTIES}

    for angle in angles:
        dr = int(round(np.sin(angle)))
        dc = int(round(np.cos(angle)))

        r_start_1 = max(0, -dr)
        r_end_1 = h - max(0, dr)
        c_start_1 = max(0, -dc)
        c_end_1 = w - max(0, dc)

        a = q[r_start_1:r_end_1, c_start_1:c_end_1]
        b = q[r_start_1 + dr : r_end_1 + dr, c_start_1 + dc : c_end_1 + dc]

        pair_idx = a.ravel() * levels + b.ravel()
        mat = np.bincount(pair_idx, minlength=levels * levels).reshape(levels, levels).astype(np.float64)
        # Symétrisation et normalisation
        mat = mat + mat.T
        total = float(mat.sum())
        if total > 0.0:
            mat /= total

        acc["contrast"].append(float(np.sum(mat * diff_sq)))
        acc["dissimilarity"].append(float(np.sum(mat * abs_diff)))
        acc["homogeneity"].append(float(np.sum(mat * inv_homog)))
        acc["energy"].append(float(np.sqrt(np.sum(mat * mat))))

        mean_i = float(np.sum(mat * i_idx))
        mean_j = float(np.sum(mat * j_idx))
        var_i = float(np.sum(mat * ((i_idx - mean_i) ** 2)))
        var_j = float(np.sum(mat * ((j_idx - mean_j) ** 2)))
        denom = np.sqrt(var_i * var_j)
        if denom > 1e-12:
            corr = float(np.sum(mat * (i_idx - mean_i) * (j_idx - mean_j)) / denom)
        else:
            corr = 1.0
        acc["correlation"].append(corr)

    return {prop: float(np.mean(vals)) for prop, vals in acc.items()}


def extract_glcm_features(img_gray: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Calcule les 5 propriétés de Haralick à partir de la matrice de co-occurrence
    GLCM moyennées sur 4 angles `[0, pi/4, pi/2, 3*pi/4]`.

    Returns
    -------
    tuple[np.ndarray, dict[str, float]]
        - Vecteur normalisé des 5 propriétés (`float32`, shape `(5,)`)
        - Dictionnaire des valeurs brutes moyennées pour l'affichage / diagnostic
    """
    # Quantification des niveaux de gris dans [0, GLCM_LEVELS - 1]
    quantized = np.clip(
        (img_gray.astype(np.uint16) * GLCM_LEVELS) // 256,
        0,
        GLCM_LEVELS - 1,
    ).astype(np.uint8)

    raw_props: Dict[str, float] = {}
    if _HAS_SKIMAGE:
        glcm = graycomatrix(
            quantized,
            distances=GLCM_DISTANCES,
            angles=GLCM_ANGLES,
            levels=GLCM_LEVELS,
            symmetric=True,
            normed=True,
        )
        for prop in GLCM_PROPERTIES:
            raw_props[prop] = float(np.mean(graycoprops(glcm, prop)))
    else:
        raw_props = _glcm_props_numpy(
            quantized=quantized,
            levels=GLCM_LEVELS,
            angles=GLCM_ANGLES,
        )

    scaled_values: list[float] = []
    max_level = float(GLCM_LEVELS - 1)

    for prop in GLCM_PROPERTIES:
        val = raw_props[prop]
        # Ramène chaque propriété sur une échelle comparable ~[0, 1]
        if prop == "contrast":
            scaled_values.append(val / (max_level * max_level))
        elif prop == "dissimilarity":
            scaled_values.append(val / max_level)
        elif prop == "correlation":
            scaled_values.append((val + 1.0) / 2.0)
        else:
            scaled_values.append(val)

    glcm_vec = np.asarray(scaled_values, dtype=np.float32)
    return glcm_vec, raw_props


def _classify_hsv_color_fr(h: float, s: float, v: float) -> str:
    """
    Traduit une couleur dominante HSV (échelle OpenCV : H in [0, 179], S et V in [0, 255])
    en nom de couleur vestimentaire en français.
    """
    if v < 45:
        return "Noir"
    if s < 38 or (s < 55 and v < 75):
        if v >= 200:
            return "Blanc"
        if v >= 145:
            return "Gris clair"
        if v >= 75:
            return "Gris"
        return "Gris foncé"

    # Tons chauds peu saturés et lumineux -> Beige / Crème
    if 10 <= h <= 30 and s < 95 and v >= 145:
        return "Beige"

    if h < 8 or h >= 165:
        if v < 140:
            return "Bordeaux"
        if s < 125 and v >= 160:
            return "Rose"
        return "Rouge"
    if h < 22:
        if v < 135:
            return "Marron"
        if s < 110 and v >= 160:
            return "Beige"
        return "Orange"
    if h < 35:
        if v < 130:
            return "Kaki"
        if s < 100 and v >= 165:
            return "Beige"
        return "Jaune"
    if h < 85:
        return "Vert foncé" if v < 100 else "Vert"
    if h < 102:
        return "Bleu pétrole" if v < 115 else "Turquoise"
    if h < 132:
        if v < 115:
            return "Bleu marine"
        if s < 100 and v >= 160:
            return "Bleu clair"
        return "Bleu"
    if h < 155:
        return "Violet"
    return "Bordeaux" if v < 140 else "Rose"


def detect_dominant_color(img_bgr: np.ndarray, k_clusters: int = 3) -> Dict[str, Any]:
    """
    Détecte la couleur dominante du vêtement en se concentrant sur la région
    centrale elliptique tout en écartant la couleur d'arrière-plan estimée
    depuis les bords de l'image, puis en appliquant K-Means (`cv2.kmeans`).

    Returns
    -------
    dict[str, Any]
        Dictionnaire contenant `name` (nom FR), `hex` (`#RRGGBB`),
        `rgb` `(R, G, B)`, `hsv` `(H, S, V)` et `ratio` (part du cluster dominant).
    """
    small = cv2.resize(img_bgr, (128, 128), interpolation=cv2.INTER_AREA)
    h, w, _ = small.shape

    # Estimation de la couleur de fond depuis les 4 bordures (12 % de marge)
    margin = max(int(min(h, w) * 0.12), 4)
    border_pixels = np.concatenate(
        [
            small[:margin, :, :].reshape(-1, 3),
            small[-margin:, :, :].reshape(-1, 3),
            small[margin:-margin, :margin, :].reshape(-1, 3),
            small[margin:-margin, -margin:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_bgr = np.median(border_pixels, axis=0).astype(np.float32)

    # Masque elliptique central centré sur le vêtement
    yy, xx = np.ogrid[:h, :w]
    cy, cx = h / 2.0, w / 2.0
    ry, rx = h * 0.32, w * 0.32
    center_mask = (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2) <= 1.0
    center_pixels = small[center_mask].astype(np.float32)

    # Filtrage des pixels centraux trop proches de l'arrière-plan (si suffisamment de pixels restent)
    dists_to_bg = np.linalg.norm(center_pixels - bg_bgr, axis=1)
    fg_pixels = center_pixels[dists_to_bg > 28.0]
    pixels = fg_pixels if len(fg_pixels) >= int(0.25 * len(center_pixels)) else center_pixels

    if len(pixels) < k_clusters:
        dom_bgr = np.median(center_pixels, axis=0).astype(np.uint8)
        ratio = 1.0
    else:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
        _, labels, centers = cv2.kmeans(
            pixels,
            K=k_clusters,
            bestLabels=None,
            criteria=criteria,
            attempts=3,
            flags=cv2.KMEANS_PP_CENTERS,
        )
        counts = np.bincount(labels.ravel(), minlength=k_clusters)
        best_idx = int(np.argmax(counts))
        dom_bgr = np.clip(np.round(centers[best_idx]), 0, 255).astype(np.uint8)
        ratio = float(counts[best_idx] / max(int(counts.sum()), 1))

    # Conversion BGR -> RGB et HSV (OpenCV)
    bgr_pixel = dom_bgr.reshape(1, 1, 3)
    hsv_pixel = cv2.cvtColor(bgr_pixel, cv2.COLOR_BGR2HSV)[0, 0]
    b_val, g_val, r_val = int(dom_bgr[0]), int(dom_bgr[1]), int(dom_bgr[2])
    h_val, s_val, v_val = int(hsv_pixel[0]), int(hsv_pixel[1]), int(hsv_pixel[2])

    return {
        "name": _classify_hsv_color_fr(h_val, s_val, v_val),
        "hex": f"#{r_val:02X}{g_val:02X}{b_val:02X}",
        "rgb": (r_val, g_val, b_val),
        "hsv": (h_val, s_val, v_val),
        "ratio": round(ratio, 3),
    }


def _l2_normalize(vec: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Normalise un vecteur 1D en norme L2 (norme euclidienne unitaire)."""
    norm = float(np.linalg.norm(vec))
    return (vec / max(norm, eps)).astype(np.float32)


def extract_features(
    image_path_or_array: ImageInput,
    color_weight: float = 0.7,
) -> Dict[str, Any]:
    """
    Pipeline complet d'extraction de caractéristiques pour une image donnée.

    Parameters
    ----------
    image_path_or_array : ImageInput
        Chemin, octets, image PIL ou tableau NumPy BGR.
    color_weight : float, default=0.7
        Pondération appliquée au descripteur couleur lors de la construction
        du vecteur global concaténé (`(1 - color_weight)` pour la texture).

    Returns
    -------
    dict[str, Any]
        Dictionnaire contenant :
        - `hist_hsv`    : `np.ndarray` (288,) normalisé L1 (prêt pour Bhattacharyya)
        - `texture_vec` : `np.ndarray` (31,) normalisé L2 (26 LBP + 5 GLCM)
        - `global_vec`  : `np.ndarray` (319,) vecteur fusionné normalisé L2
        - `lbp_hist`       : `np.ndarray` (26,) histogramme LBP normalisé L1
        - `glcm_props`     : `dict[str, float]` propriétés de Haralick brutes
        - `dominant_color` : `dict[str, Any]` couleur dominante détectée (`name`, `hex`, `rgb`, `hsv`, `ratio`)
    """
    img_bgr, img_hsv, img_gray = preprocess_image(image_path_or_array)

    # 1. Descripteur couleur HSV (288-D, normalisé L1 pour cv2.HISTCMP_BHATTACHARYYA)
    hist_hsv = extract_hsv_histogram(img_hsv)
    dominant_color = detect_dominant_color(img_bgr)

    # 2. Descripteurs de texture : LBP (26-D) + GLCM (5-D) -> 31-D
    lbp_hist = extract_lbp_histogram(img_gray)
    glcm_vec, glcm_props = extract_glcm_features(img_gray)
    texture_raw = np.concatenate([_l2_normalize(lbp_hist), _l2_normalize(glcm_vec)])
    texture_vec = _l2_normalize(texture_raw)

    # 3. Fusion pondérée et normalisation L2 globale (319-D)
    w_c = float(np.clip(color_weight, 0.0, 1.0))
    w_t = 1.0 - w_c
    hsv_l2 = _l2_normalize(hist_hsv)
    global_raw = np.concatenate([w_c * hsv_l2, w_t * texture_vec])
    global_vec = _l2_normalize(global_raw)

    return {
        "hist_hsv": hist_hsv,
        "texture_vec": texture_vec,
        "global_vec": global_vec,
        "lbp_hist": lbp_hist,
        "glcm_props": glcm_props,
        "dominant_color": dominant_color,
    }
