"""
Moteur de recherche par similarité visuelle (CBIR) et évaluation Precision@K.

Charge l'index pré-calculé dans `index/` et permet de rechercher les Top-N images
les plus proches selon 3 métriques :
  1. `bhattacharyya` : Distance de Bhattacharyya (`cv2.HISTCMP_BHATTACHARYYA`) sur
     les histogrammes HSV combinée à la distance euclidienne normalisée sur la
     texture avec pondération `alpha` :
       D_total = alpha * D_couleur + (1 - alpha) * D_texture
  2. `euclidean`     : Distance euclidienne (L2) globale sur le vecteur fusionné.
  3. `cosine`        : Distance cosinus globale sur le vecteur fusionné.
"""

from __future__ import annotations

import argparse
import pickle
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.spatial.distance import cdist

from features import ImageInput, extract_features
from index_dataset import DEFAULT_INDEX_DIR, PROJECT_ROOT

SUPPORTED_METRICS = ("bhattacharyya", "euclidean", "cosine")


def compute_precision_at_k(
    query_label: Optional[str],
    retrieved_labels: Sequence[str],
    k: int,
) -> Optional[float]:
    """
    Calcule la métrique Precision@K entre la catégorie réelle de la requête
    et les catégories des K premiers résultats retournés.

    Parameters
    ----------
    query_label : str | None
        Catégorie réelle de l'image requête (si connue).
    retrieved_labels : Sequence[str]
        Catégories des images retournées, ordonnées par rang croissant.
    k : int
        Nombre de premiers résultats pris en compte.

    Returns
    -------
    float | None
        Score dans `[0.0, 1.0]`, ou `None` si `query_label` est inconnu ou `k <= 0`.
    """
    if not query_label or query_label.strip().lower() in {"", "inconnu", "unknown"}:
        return None
    if k <= 0 or not retrieved_labels:
        return None

    effective_k = min(k, len(retrieved_labels))
    target = query_label.strip().lower()
    hits = sum(
        1 for lbl in retrieved_labels[:effective_k]
        if str(lbl).strip().lower() == target
    )
    return hits / float(effective_k)


class CBIRSearchEngine:
    """Moteur d'inférence CBIR basé sur les matrices pré-indexées dans `index/`."""

    def __init__(self, index_dir: Path = DEFAULT_INDEX_DIR) -> None:
        self.index_dir = Path(index_dir)
        self.features_matrix: np.ndarray
        self.hsv_matrix: np.ndarray
        self.texture_matrix: np.ndarray
        self.metadata: List[Dict[str, str]]
        self._load_index()

    def _load_index(self) -> None:
        """Charge en mémoire les matrices NumPy et les métadonnées depuis `index/`."""
        required_files = (
            "features_matrix.npy",
            "hsv_matrix.npy",
            "texture_matrix.npy",
            "metadata.pkl",
        )
        missing = [f for f in required_files if not (self.index_dir / f).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Fichiers d'index manquants dans {self.index_dir} : {missing}. "
                "Exécutez d'abord `python index_dataset.py`."
            )

        self.features_matrix = np.load(self.index_dir / "features_matrix.npy").astype(np.float32)
        self.hsv_matrix = np.load(self.index_dir / "hsv_matrix.npy").astype(np.float32)
        self.texture_matrix = np.load(self.index_dir / "texture_matrix.npy").astype(np.float32)

        with (self.index_dir / "metadata.pkl").open("rb") as f:
            self.metadata = pickle.load(f)

        n = len(self.metadata)
        if not (
            self.features_matrix.shape[0] == n
            and self.hsv_matrix.shape[0] == n
            and self.texture_matrix.shape[0] == n
        ):
            raise ValueError(
                "Incohérence dans l'index : les dimensions des matrices ne correspondent "
                f"pas au nombre d'entrées dans metadata.pkl ({n})."
            )

    def get_summary(self) -> Dict[str, Any]:
        """Retourne les statistiques clés de l'index chargé."""
        labels = [m["label"] for m in self.metadata]
        return {
            "num_images": len(self.metadata),
            "num_categories": len(set(labels)),
            "global_dim": int(self.features_matrix.shape[1]),
            "hsv_dim": int(self.hsv_matrix.shape[1]),
            "texture_dim": int(self.texture_matrix.shape[1]),
            "categories": sorted(set(labels)),
        }

    def get_random_sample(
        self,
        category: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> Dict[str, str]:
        """Sélectionne aléatoirement une image de test depuis le dataset indexé."""
        candidates = self.metadata
        if category and category.lower() not in {"toutes", "all"}:
            candidates = [
                m for m in self.metadata
                if m["label"].lower() == category.lower()
            ]
        if not candidates:
            raise ValueError(f"Aucune image trouvée pour la catégorie : {category}")
        rng = random.Random(seed)
        return dict(rng.choice(candidates))

    def _compute_bhattacharyya_hybrid(
        self,
        query_hsv: np.ndarray,
        query_texture: np.ndarray,
        alpha: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Calcule :
          - D_couleur via `cv2.compareHist(..., cv2.HISTCMP_BHATTACHARYYA)` dans [0, 1]
          - D_texture via distance euclidienne normalisée dans [0, 1]
          - D_total = alpha * D_couleur + (1 - alpha) * D_texture
        """
        q_hsv = np.ascontiguousarray(query_hsv, dtype=np.float32)
        n = self.hsv_matrix.shape[0]
        color_dists = np.empty(n, dtype=np.float32)

        for i in range(n):
            color_dists[i] = cv2.compareHist(
                q_hsv,
                self.hsv_matrix[i],
                cv2.HISTCMP_BHATTACHARYYA,
            )
        color_dists = np.clip(color_dists, 0.0, 1.0)

        # Les vecteurs texture étant normalisés L2, la distance L2 est dans [0, 2]
        tex_raw = cdist(
            query_texture.reshape(1, -1),
            self.texture_matrix,
            metric="euclidean",
        ).ravel().astype(np.float32)
        texture_dists = np.clip(tex_raw / 2.0, 0.0, 1.0)

        a = float(np.clip(alpha, 0.0, 1.0))
        total_dists = a * color_dists + (1.0 - a) * texture_dists
        return total_dists, color_dists, texture_dists

    def _resolve_valid_path(self, meta: Dict[str, str]) -> str:
        """Retourne un chemin valide sur disque pour une entrée des métadonnées."""
        raw_path = Path(meta["path"])
        if raw_path.is_file():
            return str(raw_path)
        rel_path = meta.get("rel_path")
        if rel_path:
            candidate = PROJECT_ROOT / rel_path
            if candidate.is_file():
                return str(candidate)
        return str(raw_path)

    def search_similar(
        self,
        query_image: ImageInput,
        top_n: int = 5,
        metric: str = "bhattacharyya",
        alpha: float = 0.7,
        exclude_path: Optional[str] = None,
        precomputed_features: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Recherche les `top_n` images les plus similaires à `query_image`.

        Parameters
        ----------
        query_image : ImageInput
            Chemin, image PIL, tableau NumPy BGR ou octets de l'image requête.
        top_n : int, default=5
            Nombre de résultats les plus proches à retourner.
        metric : {"bhattacharyya", "euclidean", "cosine"}, default="bhattacharyya"
            Métrique de distance utilisée pour le classement.
        alpha : float, default=0.7
            Poids Couleur vs Texture (dans `[0, 1]`) pour la distance hybride.
        exclude_path : str | None
            Chemin éventuel à exclure des résultats (utile si la requête provient du dataset).
        precomputed_features : dict | None
            Caractéristiques déjà extraites via `extract_features()` pour éviter un double calcul.

        Returns
        -------
        list[dict[str, Any]]
            Liste ordonnée des résultats (`rank`, `path`, `filename`, `label`,
            `distance`, `similarity`, `color_distance`, `texture_distance`).
        """
        metric_key = metric.strip().lower()
        if metric_key not in SUPPORTED_METRICS:
            raise ValueError(
                f"Métrique inconnue : {metric!r}. Valeurs acceptées : {SUPPORTED_METRICS}."
            )

        feats = (
            precomputed_features
            if precomputed_features is not None
            else extract_features(query_image)
        )

        color_dists: Optional[np.ndarray] = None
        texture_dists: Optional[np.ndarray] = None

        if metric_key == "bhattacharyya":
            distances, color_dists, texture_dists = self._compute_bhattacharyya_hybrid(
                query_hsv=feats["hist_hsv"],
                query_texture=feats["texture_vec"],
                alpha=alpha,
            )
            similarities = np.clip(1.0 - distances, 0.0, 1.0) * 100.0

        elif metric_key == "euclidean":
            distances = cdist(
                feats["global_vec"].reshape(1, -1),
                self.features_matrix,
                metric="euclidean",
            ).ravel().astype(np.float32)
            # Vecteurs unitaires -> distance L2 dans [0, 2]
            similarities = np.clip(1.0 - (distances / 2.0), 0.0, 1.0) * 100.0

        else:  # "cosine"
            distances = cdist(
                feats["global_vec"].reshape(1, -1),
                self.features_matrix,
                metric="cosine",
            ).ravel().astype(np.float32)
            distances = np.nan_to_num(distances, nan=1.0)
            similarities = np.clip(1.0 - distances, 0.0, 1.0) * 100.0

        # Exclut l'image requête si elle fait partie du dataset
        if exclude_path is not None:
            norm_exclude = str(Path(exclude_path).resolve()).lower()
            for idx, meta in enumerate(self.metadata):
                if str(Path(self._resolve_valid_path(meta)).resolve()).lower() == norm_exclude:
                    distances[idx] = np.inf

        n_total = len(self.metadata)
        k = min(max(int(top_n), 1), n_total)
        top_indices = np.argpartition(distances, k - 1)[:k]
        top_indices = top_indices[np.argsort(distances[top_indices])]

        results: List[Dict[str, Any]] = []
        for rank, idx in enumerate(top_indices, start=1):
            if not np.isfinite(distances[idx]):
                continue
            meta = self.metadata[int(idx)]
            item: Dict[str, Any] = {
                "rank": rank,
                "image_id": meta.get("image_id", ""),
                "path": self._resolve_valid_path(meta),
                "filename": meta["filename"],
                "label": meta["label"],
                "distance": round(float(distances[idx]), 4),
                "similarity": round(float(similarities[idx]), 2),
            }
            if color_dists is not None and texture_dists is not None:
                item["color_distance"] = round(float(color_dists[idx]), 4)
                item["texture_distance"] = round(float(texture_dists[idx]), 4)
            results.append(item)

        return results


# Cache léger pour les appels directs à la fonction module-level `search_similar`
_DEFAULT_ENGINE: Optional[CBIRSearchEngine] = None


def search_similar(
    query_image: ImageInput,
    top_n: int = 5,
    metric: str = "bhattacharyya",
    alpha: float = 0.7,
    index_dir: Path = DEFAULT_INDEX_DIR,
    exclude_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Fonction utilitaire de haut niveau pour lancer une recherche CBIR en une ligne.
    """
    global _DEFAULT_ENGINE
    target_dir = Path(index_dir)
    if _DEFAULT_ENGINE is None or _DEFAULT_ENGINE.index_dir.resolve() != target_dir.resolve():
        _DEFAULT_ENGINE = CBIRSearchEngine(index_dir=target_dir)

    return _DEFAULT_ENGINE.search_similar(
        query_image=query_image,
        top_n=top_n,
        metric=metric,
        alpha=alpha,
        exclude_path=exclude_path,
    )


def parse_args() -> argparse.Namespace:
    """Analyse les arguments CLI pour tester une recherche depuis le terminal."""
    parser = argparse.ArgumentParser(
        description="Recherche d'images similaires (CBIR) en ligne de commande."
    )
    parser.add_argument("--query", type=Path, required=True, help="Chemin de l'image requête.")
    parser.add_argument("--top-n", type=int, default=5, help="Nombre de résultats (défaut: 5).")
    parser.add_argument(
        "--metric",
        choices=SUPPORTED_METRICS,
        default="bhattacharyya",
        help="Métrique de distance (défaut: bhattacharyya).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.7,
        help="Poids couleur vs texture dans [0, 1] (défaut: 0.7).",
    )
    parser.add_argument("--label", type=str, default=None, help="Catégorie réelle (pour Precision@K).")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    matches = search_similar(
        query_image=args.query,
        top_n=args.top_n,
        metric=args.metric,
        alpha=args.alpha,
        exclude_path=str(args.query),
    )
    print(f"\nTop-{len(matches)} résultats ({args.metric}, alpha={args.alpha}) pour {args.query.name} :")
    for m in matches:
        print(
            f"  #{m['rank']:2d} | sim={m['similarity']:6.2f}% | "
            f"dist={m['distance']:.4f} | {m['label']:12s} | {m['filename']}"
        )

    if args.label:
        p_at_k = compute_precision_at_k(
            args.label,
            [m["label"] for m in matches],
            k=args.top_n,
        )
        if p_at_k is not None:
            print(f"\nPrecision@{args.top_n} : {p_at_k * 100:.1f}%")
