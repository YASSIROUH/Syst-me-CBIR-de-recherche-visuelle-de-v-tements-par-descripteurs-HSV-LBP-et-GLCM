"""
Interface web interactive Streamlit pour le système CBIR (Clothing Dataset).

Permet de :
  - Configurer la métrique (Bhattacharyya Hybride, Euclidienne, Cosinus),
    le poids Couleur vs Texture (alpha) et le nombre de résultats (Top-N).
  - Lancer ou recharger l'indexation hors-ligne directement depuis la barre latérale.
  - Rechercher par image importée (jpg, png, webp) ou image aléatoire du dataset.
  - Visualiser les descripteurs extraits (HSV + LBP + Haralick GLCM) et évaluer
    les résultats via Precision@K.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from features import HSV_BINS, extract_features
from index_dataset import DEFAULT_DATASET_DIR, DEFAULT_INDEX_DIR, index_dataset
from search_engine import CBIRSearchEngine, compute_precision_at_k

# Configuration générale de la page Streamlit
st.set_page_config(
    page_title="CBIR — Recherche Visuelle Clothing Dataset",
    page_icon="👕",
    layout="wide",
    initial_sidebar_state="expanded",
)

METRIC_OPTIONS: Dict[str, str] = {
    "Bhattacharyya Hybride": "bhattacharyya",
    "Euclidienne": "euclidean",
    "Cosinus": "cosine",
}


@st.cache_resource(show_spinner="Chargement de l'index CBIR...")
def load_search_engine(index_dir: str) -> Optional[CBIRSearchEngine]:
    """Charge et met en cache le moteur de recherche CBIR."""
    try:
        return CBIRSearchEngine(index_dir=Path(index_dir))
    except FileNotFoundError:
        return None


def open_pil_image(path_or_bytes: Any) -> Image.Image:
    """Charge une image PIL en RGB en respectant l'orientation EXIF."""
    img = Image.open(path_or_bytes)
    return ImageOps.exif_transpose(img).convert("RGB")


def plot_feature_visualization(feats: Dict[str, Any]) -> plt.Figure:
    """
    Génère une figure Matplotlib compacte visualisant :
      1. L'histogramme HSV agrégé (profils H, S, V)
      2. L'histogramme de texture LBP (26 bins uniformes)
    """
    hist_3d = feats["hist_hsv"].reshape(HSV_BINS)  # (8, 12, 3)
    h_profile = hist_3d.sum(axis=(1, 2))
    s_profile = hist_3d.sum(axis=(0, 2))
    v_profile = hist_3d.sum(axis=(0, 1))
    lbp_hist = feats["lbp_hist"]

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.1), dpi=110)
    fig.patch.set_facecolor("white")

    # Sous-graphique 1 : Distribution des canaux HSV
    ax1 = axes[0]
    ax1.bar(
        np.arange(len(h_profile)),
        h_profile,
        color="#3b82f6",
        alpha=0.85,
        label=f"Teinte H ({HSV_BINS[0]} bins)",
    )
    ax1.plot(
        np.linspace(0, len(h_profile) - 1, len(s_profile)),
        s_profile,
        color="#10b981",
        marker="o",
        linewidth=1.8,
        markersize=4,
        label=f"Saturation S ({HSV_BINS[1]} bins)",
    )
    ax1.plot(
        np.linspace(0, len(h_profile) - 1, len(v_profile)),
        v_profile,
        color="#f59e0b",
        marker="s",
        linewidth=1.8,
        markersize=4,
        label=f"Valeur V ({HSV_BINS[2]} bins)",
    )
    ax1.set_title("Profil Couleur HSV (288-D)", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Bins")
    ax1.set_ylabel("Proportion normalisée")
    ax1.legend(fontsize=7.5, frameon=False)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Sous-graphique 2 : Histogramme de texture LBP
    ax2 = axes[1]
    ax2.bar(
        np.arange(len(lbp_hist)),
        lbp_hist,
        color="#6366f1",
        alpha=0.85,
    )
    ax2.set_title("Texture LBP Uniforme (26 bins)", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Motif LBP (P=24, R=3)")
    ax2.set_ylabel("Fréquence")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    return fig


def render_sidebar(engine: Optional[CBIRSearchEngine]) -> Tuple[str, str, float, int]:
    """Affiche la barre latérale de configuration et les actions d'indexation."""
    st.sidebar.title("⚙️ Paramètres CBIR")

    metric_label = st.sidebar.selectbox(
        "Métrique de distance",
        options=list(METRIC_OPTIONS.keys()),
        index=0,
        help=(
            "Bhattacharyya Hybride combine cv2.HISTCMP_BHATTACHARYYA sur HSV "
            "avec la distance euclidienne normalisée sur la texture."
        ),
    )
    metric_key = METRIC_OPTIONS[metric_label]

    alpha = st.sidebar.slider(
        "Poids Couleur vs Texture (α)",
        min_value=0.0,
        max_value=1.0,
        value=0.70,
        step=0.05,
        disabled=(metric_key != "bhattacharyya"),
        help="D_total = α · D_couleur + (1 - α) · D_texture (actif en mode Bhattacharyya Hybride).",
    )

    top_n = st.sidebar.slider(
        "Nombre de résultats (Top-N)",
        min_value=3,
        max_value=15,
        value=6,
        step=1,
    )

    st.sidebar.divider()
    st.sidebar.subheader("📦 Gestion de l'index")

    if engine is not None:
        summary = engine.get_summary()
        st.sidebar.success(
            f"Index actif : **{summary['num_images']}** images "
            f"({summary['num_categories']} catégories)\n\n"
            f"Vecteurs : HSV `{summary['hsv_dim']}` · Texture `{summary['texture_dim']}` · "
            f"Global `{summary['global_dim']}`"
        )
    else:
        st.sidebar.warning("Aucun index trouvé dans `./index/`. Lancez l'indexation ci-dessous.")

    limit_opt = st.sidebar.number_input(
        "Limite d'images (0 = tout le dataset)",
        min_value=0,
        max_value=20000,
        value=0,
        step=100,
        help="Utile pour tester rapidement sur un sous-ensemble (ex: 500 images).",
    )

    col_idx1, col_idx2 = st.sidebar.columns(2)
    run_index_clicked = col_idx1.button("🔄 Indexer", use_container_width=True)
    reload_clicked = col_idx2.button("♻️ Recharger", use_container_width=True)

    if reload_clicked:
        load_search_engine.clear()
        st.rerun()

    if run_index_clicked:
        progress_bar = st.sidebar.progress(0.0, text="Indexation en cours...")

        def _on_progress(done: int, total: int) -> None:
            ratio = min(max(done / max(total, 1), 0.0), 1.0)
            progress_bar.progress(ratio, text=f"Indexation : {done}/{total} images")

        try:
            summary = index_dataset(
                dataset_dir=DEFAULT_DATASET_DIR,
                index_dir=DEFAULT_INDEX_DIR,
                limit=int(limit_opt) if limit_opt > 0 else None,
                show_progress=False,
                progress_callback=_on_progress,
            )
            progress_bar.progress(1.0, text="Indexation terminée !")
            st.sidebar.success(
                f"{summary['indexed_count']} images indexées en {summary['duration_seconds']} s."
            )
            load_search_engine.clear()
            st.rerun()
        except Exception as exc:
            progress_bar.empty()
            st.sidebar.error(f"Erreur d'indexation : {exc}")

    return metric_label, metric_key, float(alpha), int(top_n)


def render_results_grid(
    results: List[Dict[str, Any]],
    query_label: Optional[str],
    top_n: int,
) -> None:
    """Affiche les résultats Top-N dans une grille responsive Streamlit."""
    cols_per_row = 3 if top_n <= 6 else 4
    known_label = (
        query_label.strip().lower()
        if query_label and query_label.strip().lower() not in {"", "inconnu", "unknown"}
        else None
    )

    for row_start in range(0, len(results), cols_per_row):
        row_items = results[row_start : row_start + cols_per_row]
        cols = st.columns(cols_per_row)
        for col, item in zip(cols, row_items):
            with col:
                with st.container(border=True):
                    try:
                        img = open_pil_image(item["path"])
                        st.image(img, use_container_width=True)
                    except Exception:
                        st.warning(f"Image introuvable : {item['filename']}")

                    match_badge = ""
                    if known_label is not None:
                        is_match = item["label"].strip().lower() == known_label
                        match_badge = " ✅" if is_match else " ❌"

                    st.markdown(f"**#{item['rank']} — {item['label']}{match_badge}**")
                    st.caption(
                        f"Distance : `{item['distance']:.4f}`  \n"
                        f"Similarité : **{item['similarity']:.1f}%**"
                    )
                    if "color_distance" in item and "texture_distance" in item:
                        st.caption(
                            f"Couleur : `{item['color_distance']:.3f}` · "
                            f"Texture : `{item['texture_distance']:.3f}`"
                        )


def main() -> None:
    """Point d'entrée principal de l'application Streamlit."""
    st.title("👕 CBIR — Recherche d'Images par Similarité Visuelle")
    st.caption(
        "Descripteurs couleur (Histogramme 3D HSV 288-D) + texture "
        "(LBP 26-D & Haralick GLCM 5-D) sur le Clothing Dataset."
    )

    engine = load_search_engine(str(DEFAULT_INDEX_DIR))
    metric_label, metric_key, alpha, top_n = render_sidebar(engine)

    if engine is None:
        st.info(
            "L'index n'a pas encore été généré. Cliquez sur **🔄 Indexer** dans la "
            "barre latérale ou exécutez `python index_dataset.py` dans le terminal."
        )
        return

    summary = engine.get_summary()
    categories = summary["categories"]

    # Sélection de la source de l'image requête
    source_mode = st.radio(
        "Source de l'image requête",
        options=["📤 Importer une image", "🎲 Image aléatoire du dataset"],
        horizontal=True,
    )

    query_pil: Optional[Image.Image] = None
    query_name: str = ""
    query_label: Optional[str] = None
    exclude_path: Optional[str] = None

    if source_mode == "📤 Importer une image":
        col_up, col_lbl = st.columns([2, 1])
        uploaded = col_up.file_uploader(
            "Choisissez une image requête (JPG, PNG, WebP)",
            type=["jpg", "jpeg", "png", "webp"],
        )
        selected_manual_label = col_lbl.selectbox(
            "Catégorie réelle (optionnel, pour Precision@K)",
            options=["Inconnu"] + categories,
            index=0,
        )
        if uploaded is not None:
            try:
                query_pil = open_pil_image(uploaded)
                query_name = uploaded.name
                query_label = (
                    None if selected_manual_label == "Inconnu" else selected_manual_label
                )
            except Exception as exc:
                st.error(f"Impossible d'ouvrir l'image importée : {exc}")
                return
    else:
        col_cat, col_btn = st.columns([2, 1])
        chosen_cat = col_cat.selectbox(
            "Filtrer le tirage par catégorie",
            options=["Toutes"] + categories,
            index=0,
        )
        draw_new = col_btn.button(
            "🎲 Nouvelle image aléatoire",
            use_container_width=True,
        )

        if (
            "random_sample" not in st.session_state
            or draw_new
            or st.session_state.get("random_cat") != chosen_cat
        ):
            st.session_state["random_sample"] = engine.get_random_sample(category=chosen_cat)
            st.session_state["random_cat"] = chosen_cat

        sample = st.session_state["random_sample"]
        try:
            query_pil = open_pil_image(sample["path"])
            query_name = sample["filename"]
            query_label = sample["label"]
            exclude_path = sample["path"]
        except Exception as exc:
            st.error(f"Impossible de charger l'image sélectionnée : {exc}")
            return

    if query_pil is None:
        st.info("Importez une image ou passez en mode **Image aléatoire du dataset** pour lancer une recherche.")
        return

    # Extraction des caractéristiques et recherche
    t0 = time.perf_counter()
    try:
        query_feats = extract_features(query_pil)
        results = engine.search_similar(
            query_image=query_pil,
            top_n=top_n,
            metric=metric_key,
            alpha=alpha,
            exclude_path=exclude_path,
            precomputed_features=query_feats,
        )
    except Exception as exc:
        st.error(f"Erreur pendant l'analyse ou la recherche : {exc}")
        return
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Affichage côte à côte : Image requête & Visualisation des caractéristiques
    st.divider()
    col_query, col_vis = st.columns([1, 2], gap="large")

    with col_query:
        st.subheader("🖼️ Image requête")
        st.image(query_pil, use_container_width=True)
        label_display = query_label if query_label else "Inconnue"
        dom_color = query_feats["dominant_color"]
        st.markdown(
            f"**Fichier :** `{query_name}`  \n"
            f"**Catégorie :** `{label_display}`  \n"
            f"**Couleur détectée :** "
            f"<span style='display:inline-block;width:12px;height:12px;border-radius:3px;"
            f"background:{dom_color['hex']};border:1px solid rgba(128,128,128,0.5);"
            f"vertical-align:middle;margin-right:5px;'></span>"
            f"`{dom_color['name']}` ({dom_color['hex']})",
            unsafe_allow_html=True,
        )

    with col_vis:
        st.subheader("📊 Descripteurs extraits")
        fig = plot_feature_visualization(query_feats)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        glcm = query_feats["glcm_props"]
        dom_color = query_feats["dominant_color"]
        st.caption(
            f"Dimensions extraites : HSV **{len(query_feats['hist_hsv'])}** · "
            f"Texture **{len(query_feats['texture_vec'])}** (LBP 26 + GLCM 5) · "
            f"Global **{len(query_feats['global_vec'])}**"
        )
        # Couleur détectée placée directement à côté de Contrast et des métriques GLCM
        metric_cols = st.columns(6)
        with metric_cols[0]:
            st.metric(
                "Couleur",
                dom_color["name"],
                delta=dom_color["hex"],
                delta_color="off",
                help=f"Couleur dominante détectée sur le vêtement (RGB {dom_color['rgb']}, part {dom_color['ratio'] * 100:.0f}%).",
            )
            st.markdown(
                f"<div style='height:8px;border-radius:4px;background:{dom_color['hex']};"
                f"border:1px solid rgba(128,128,128,0.45);margin-top:-10px;'></div>",
                unsafe_allow_html=True,
            )
        for col_g, (prop_name, prop_val) in zip(metric_cols[1:], glcm.items()):
            col_g.metric(prop_name.capitalize(), f"{prop_val:.3f}")

    # Bandeau métriques d'évaluation en haut des résultats
    st.divider()
    st.subheader(f"🔍 Top-{len(results)} images similaires")

    retrieved_labels = [r["label"] for r in results]
    precision_at_k = compute_precision_at_k(query_label, retrieved_labels, k=top_n)
    avg_sim = float(np.mean([r["similarity"] for r in results])) if results else 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        f"Precision@{top_n}",
        f"{precision_at_k * 100:.1f}%" if precision_at_k is not None else "N/A",
        help="Pourcentage de résultats partageant la même catégorie que l'image requête.",
    )
    m2.metric("Similarité moyenne", f"{avg_sim:.1f}%")
    m3.metric("Temps de recherche", f"{elapsed_ms:.1f} ms")
    m4.metric(
        "Métrique active",
        metric_label,
        delta=f"α = {alpha:.2f}" if metric_key == "bhattacharyya" else "Vecteur global",
        delta_color="off",
    )

    render_results_grid(results=results, query_label=query_label, top_n=top_n)


if __name__ == "__main__":
    main()
