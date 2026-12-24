# Système CBIR de recherche visuelle de vêtements par descripteurs HSV, LBP et GLCM

Système complet de **recherche d'images par le contenu (CBIR — Content-Based Image Retrieval)** appliqué au **Clothing Dataset (Kaggle)**, combinant descripteurs de couleur et de texture, métriques de distance hybrides, évaluation `Precision@K` et interface web interactive **Streamlit**.

## Architecture du projet

```text
.
├── dataset/            # À télécharger (Clothing Dataset Kaggle : images/ + images.csv) — non versionné
├── index/              # Généré automatiquement par index_dataset.py — non versionné
├── features.py         # Prétraitement (256x256, HSV, Grayscale) et extraction HSV + LBP + GLCM
├── index_dataset.py    # Script d'indexation hors-ligne (matrice .npy + metadata.pkl)
├── search_engine.py    # Moteur de similarité (Bhattacharyya Hybride, Euclidienne, Cosinus) & Precision@K
├── app.py              # Interface utilisateur interactive Streamlit
└── requirements.txt    # Dépendances Python
```

## Descripteurs & Méthodologie

1. **Prétraitement** : Redimensionnement uniforme en `256x256` et conversions `BGR -> HSV` / niveaux de gris.
2. **Couleur (`288-D`)** : Histogramme 3D HSV `(8, 12, 3)` calculé via `cv2.calcHist` et normalisé en L1.
3. **Texture (`31-D`)** :
   - **LBP (Local Binary Patterns)** uniforme (`P=24`, `R=3`, `26` bins),
   - **GLCM (Haralick)** sur 5 propriétés (`contrast`, `dissimilarity`, `homogeneity`, `energy`, `correlation`) moyennées sur 4 angles (`0, π/4, π/2, 3π/4`).
   - Inclut un repli NumPy vectorisé équivalent si `scikit-image` n'est pas disponible (ex. Python 3.15).
4. **Métriques de distance** :
   - **Bhattacharyya Hybride** : $D_{\text{total}} = \alpha \cdot D_{\text{couleur}} + (1 - \alpha) \cdot D_{\text{texture}}$ avec $\alpha \in [0, 1]$,
   - **Euclidienne (L2)** globale,
   - **Cosinus** globale.

## Installation & Exécution

### 1. Installer les dépendances

```powershell
pip install -r requirements.txt
```

### 2. Placer le dataset

Téléchargez le **Clothing Dataset** depuis Kaggle et placez son contenu dans `dataset/archive/` (avec `images.csv` et `images_compressed/`) ou directement sous forme de sous-dossiers par catégorie dans `dataset/<Categorie>/`.

### 3. Lancer l'indexation hors-ligne

```powershell
python index_dataset.py
```

*(Optionnel pour un test rapide : `python index_dataset.py --limit 500`)*

### 4. Démarrer l'interface Streamlit

```powershell
python -m streamlit run app.py
```
