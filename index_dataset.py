"""
Script d'indexation hors-ligne (Offline) de la base d'images Clothing Dataset.

Ce script détecte automatiquement l'organisation du dossier `dataset/` :
  1. Structure Kaggle avec `images.csv` (ex: `dataset/archive/images.csv` +
     `images_compressed/` ou `images_original/`) : associe chaque image à sa
     vraie catégorie (`T-Shirt`, `Pants`, `Shoes`, `Dress`, etc.) sans doublon.
  2. Structure récursive par sous-dossiers de catégories (ex: `dataset/T-Shirt/`,
     `dataset/Pants/`, `dataset/Shoes/`, etc.) : déduit la catégorie du dossier parent.

Sauvegarde les matrices de caractéristiques et métadonnées dans `index/` :
  - `index/features_matrix.npy` : matrice (N, 319) des vecteurs globaux
  - `index/hsv_matrix.npy`      : matrice (N, 288) des histogrammes couleur HSV
  - `index/texture_matrix.npy`  : matrice (N, 31) des vecteurs texture (LBP + GLCM)
  - `index/metadata.pkl`        : chemins d'images et catégories associées
"""

from __future__ import annotations

import argparse
import csv
import pickle
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

from features import extract_features

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_DIR = PROJECT_ROOT / "dataset"
DEFAULT_INDEX_DIR = PROJECT_ROOT / "index"

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _find_csv_layout(
    dataset_dir: Path,
    use_original: bool = False,
) -> Optional[Tuple[Path, Path]]:
    """
    Recherche un fichier `images.csv` dans `dataset/` ou un de ses sous-dossiers
    (par ex. `dataset/archive/images.csv`) et le dossier d'images correspondant.
    """
    candidates = [dataset_dir / "archive", dataset_dir]
    # Recherche aussi un éventuel images.csv à un niveau plus profond
    for csv_file in sorted(dataset_dir.rglob("images.csv")):
        if csv_file.parent not in candidates:
            candidates.append(csv_file.parent)

    preferred_dirs = (
        ("images_original", "images", "images_compressed")
        if use_original
        else ("images_compressed", "images", "images_original")
    )

    for root in candidates:
        csv_path = root / "images.csv"
        if not csv_path.is_file():
            continue
        for folder_name in preferred_dirs:
            images_dir = root / folder_name
            if images_dir.is_dir():
                return csv_path, images_dir
    return None


def _resolve_image_by_id(images_dir: Path, image_id: str) -> Optional[Path]:
    """Résout un identifiant issu de `images.csv` vers un fichier image existant."""
    direct = images_dir / image_id
    if direct.is_file():
        return direct
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        candidate = images_dir / f"{image_id}{ext}"
        if candidate.is_file():
            return candidate
    return None


def discover_dataset_images(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    use_original: bool = False,
    limit: Optional[int] = None,
) -> List[Dict[str, str]]:
    """
    Collecte la liste des images et de leurs catégories dans `dataset_dir`.

    Compatible avec :
      - La structure `images.csv` + `images_compressed/` (Clothing Dataset Kaggle)
      - La structure par sous-dossiers de classes (`dataset/<Categorie>/<image>.jpg`)
    """
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dossier dataset introuvable : {dataset_dir}")

    entries: List[Dict[str, str]] = []
    csv_layout = _find_csv_layout(dataset_dir, use_original=use_original)

    if csv_layout is not None:
        csv_path, images_dir = csv_layout
        print(f"[Indexation] Mode CSV détecté : {csv_path}")
        print(f"[Indexation] Dossier images   : {images_dir}")

        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                image_id = (row.get("image") or "").strip()
                label = (row.get("label") or "Inconnu").strip()
                if not image_id:
                    continue
                img_path = _resolve_image_by_id(images_dir, image_id)
                if img_path is None:
                    continue
                entries.append(
                    {
                        "image_id": image_id,
                        "path": str(img_path.resolve()),
                        "rel_path": img_path.resolve().relative_to(PROJECT_ROOT).as_posix()
                        if img_path.resolve().is_relative_to(PROJECT_ROOT)
                        else str(img_path.resolve()),
                        "filename": img_path.name,
                        "label": label,
                    }
                )
                if limit is not None and len(entries) >= limit:
                    break
        return entries

    # Sinon, parcours récursif standard par sous-dossiers de catégories
    print(f"[Indexation] Mode sous-dossiers détecté dans : {dataset_dir}")
    for img_path in sorted(dataset_dir.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        parent_name = img_path.parent.name
        label = parent_name if img_path.parent != dataset_dir else "Inconnu"
        entries.append(
            {
                "image_id": img_path.stem,
                "path": str(img_path.resolve()),
                "rel_path": img_path.resolve().relative_to(PROJECT_ROOT).as_posix()
                if img_path.resolve().is_relative_to(PROJECT_ROOT)
                else str(img_path.resolve()),
                "filename": img_path.name,
                "label": label,
            }
        )
        if limit is not None and len(entries) >= limit:
            break

    return entries


def index_dataset(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    index_dir: Path = DEFAULT_INDEX_DIR,
    use_original: bool = False,
    limit: Optional[int] = None,
    color_weight: float = 0.7,
    show_progress: bool = True,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Dict[str, Any]:
    """
    Extrait les descripteurs visuels de toutes les images valides du dataset
    et enregistre les fichiers d'index dans `index_dir`.

    Returns
    -------
    dict[str, Any]
        Résumé de l'indexation (nombre d'images indexées, ignorées, durée, dimensions).
    """
    dataset_dir = Path(dataset_dir)
    index_dir = Path(index_dir)

    entries = discover_dataset_images(
        dataset_dir=dataset_dir,
        use_original=use_original,
        limit=limit,
    )
    if not entries:
        raise RuntimeError(
            f"Aucune image valide trouvée dans {dataset_dir}. "
            "Vérifiez que les images sont bien présentes."
        )

    global_list: List[np.ndarray] = []
    hsv_list: List[np.ndarray] = []
    texture_list: List[np.ndarray] = []
    valid_metadata: List[Dict[str, str]] = []
    corrupted_files: List[Tuple[str, str]] = []

    start_time = time.perf_counter()
    total = len(entries)
    iterator = (
        tqdm(entries, desc="Indexation CBIR", unit="img")
        if show_progress
        else entries
    )

    for idx, entry in enumerate(iterator, start=1):
        try:
            feats = extract_features(entry["path"], color_weight=color_weight)
            global_list.append(feats["global_vec"])
            hsv_list.append(feats["hist_hsv"])
            texture_list.append(feats["texture_vec"])
            valid_metadata.append(entry)
        except Exception as exc:
            corrupted_files.append((entry["filename"], str(exc)))

        if progress_callback is not None and (idx % 20 == 0 or idx == total):
            progress_callback(idx, total)

    if not valid_metadata:
        raise RuntimeError("L'extraction a échoué pour toutes les images du dataset.")

    features_matrix = np.vstack(global_list).astype(np.float32)
    hsv_matrix = np.vstack(hsv_list).astype(np.float32)
    texture_matrix = np.vstack(texture_list).astype(np.float32)

    index_dir.mkdir(parents=True, exist_ok=True)
    np.save(index_dir / "features_matrix.npy", features_matrix)
    np.save(index_dir / "hsv_matrix.npy", hsv_matrix)
    np.save(index_dir / "texture_matrix.npy", texture_matrix)

    with (index_dir / "metadata.pkl").open("wb") as f:
        pickle.dump(valid_metadata, f, protocol=pickle.HIGHEST_PROTOCOL)

    duration = time.perf_counter() - start_time
    categories = sorted({item["label"] for item in valid_metadata})
    summary: Dict[str, Any] = {
        "indexed_count": len(valid_metadata),
        "corrupted_count": len(corrupted_files),
        "num_categories": len(categories),
        "global_dim": int(features_matrix.shape[1]),
        "hsv_dim": int(hsv_matrix.shape[1]),
        "texture_dim": int(texture_matrix.shape[1]),
        "duration_seconds": round(duration, 2),
        "index_dir": str(index_dir.resolve()),
    }

    print(
        f"\n[Indexation terminée en {summary['duration_seconds']:.2f} s]\n"
        f"  Images indexées : {summary['indexed_count']} / {total}\n"
        f"  Fichiers ignorés: {summary['corrupted_count']}\n"
        f"  Catégories      : {summary['num_categories']}\n"
        f"  Dimensions      : global={summary['global_dim']}, "
        f"hsv={summary['hsv_dim']}, texture={summary['texture_dim']}\n"
        f"  Dossier index   : {summary['index_dir']}"
    )
    if corrupted_files:
        print("  Exemples de fichiers ignorés :")
        for fname, reason in corrupted_files[:5]:
            print(f"    - {fname} ({reason})")

    return summary


def parse_args() -> argparse.Namespace:
    """Analyse les arguments en ligne de commande."""
    parser = argparse.ArgumentParser(
        description="Indexation hors-ligne de la base Clothing Dataset pour CBIR."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Chemin du dossier contenant les images (défaut: ./dataset).",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=DEFAULT_INDEX_DIR,
        help="Chemin du dossier de sortie pour l'index (défaut: ./index).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Nombre maximal d'images à indexer (utile pour un test rapide).",
    )
    parser.add_argument(
        "--use-original",
        action="store_true",
        help="Utiliser `images_original/` au lieu de `images_compressed/`.",
    )
    parser.add_argument(
        "--color-weight",
        type=float,
        default=0.7,
        help="Poids couleur (entre 0 et 1) dans le vecteur global (défaut: 0.7).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    index_dataset(
        dataset_dir=args.dataset_dir,
        index_dir=args.index_dir,
        use_original=args.use_original,
        limit=args.limit,
        color_weight=args.color_weight,
    )
