# Guide des Commandes d'Exécution — Projet CBIR

Toutes les commandes nécessaires pour installer, indexer, exécuter, tester et mettre à jour le projet **Système CBIR de recherche visuelle de vêtements (HSV, LBP & GLCM)**.

---

## 1. Cloner le projet (si nouveau poste)

```powershell
git clone https://github.com/YASSIROUH/Syst-me-CBIR-de-recherche-visuelle-de-v-tements-par-descripteurs-HSV-LBP-et-GLCM.git
cd Syst-me-CBIR-de-recherche-visuelle-de-v-tements-par-descripteurs-HSV-LBP-et-GLCM
```

---

## 2. Installer les dépendances

### Option A — Installation directe avec `pip`
```powershell
pip install -r requirements.txt
```

### Option B — Environnement virtuel Python 3.12 avec `uv` *(recommandé si Python 3.15 pose problème de compilation)*
```powershell
uv venv --python 3.12
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

*(Si PowerShell bloque `Activate.ps1`, vous pouvez utiliser directement `.\.venv\Scripts\python.exe` sans activer l'environnement.)*

---

## 3. Placer le dataset

Téléchargez le **Clothing Dataset (Kaggle)** et placez-le dans :
- `dataset/archive/` (contenant `images.csv` et `images_compressed/`), **ou**
- `dataset/<Categorie>/` (un sous-dossier par catégorie : `T-Shirt`, `Pants`, `Shoes`, `Dress`, etc.).

---

## 4. Indexation hors-ligne (`index_dataset.py`)

Crée le dossier `index/` contenant `features_matrix.npy`, `hsv_matrix.npy`, `texture_matrix.npy` et `metadata.pkl`.

```powershell
# Indexer tout le dataset (images_compressed par défaut)
python index_dataset.py

# Test rapide sur les 500 premières images uniquement
python index_dataset.py --limit 500

# Indexer les images haute résolution (images_original)
python index_dataset.py --use-original

# Personnaliser le poids couleur dans le vecteur global (défaut : 0.7)
python index_dataset.py --color-weight 0.7
```

---

## 5. Lancer le Dashboard Streamlit (`app.py`)

```powershell
# Commande recommandée (fonctionne même si `streamlit` n'est pas dans le PATH)
python -m streamlit run app.py

# Ou via l'environnement virtuel .venv
.\.venv\Scripts\streamlit.exe run app.py

# Lancer sur un autre port (exemple : 8502)
python -m streamlit run app.py --server.port 8502
```

Puis ouvrez le lien affiché dans le terminal (par défaut `http://localhost:8501`).

---

## 6. Recherche & Évaluation depuis le terminal (`search_engine.py`)

```powershell
# Recherche avec Bhattacharyya Hybride (défaut, α = 0.7) + calcul Precision@6
python search_engine.py --query "dataset\archive\images_compressed\13cdd036-7605-4194-a0ec-29cee3f5e566.jpg" --top-n 6 --metric bhattacharyya --alpha 0.7 --label "T-Shirt"

# Recherche avec la distance Euclidienne (L2)
python search_engine.py --query "dataset\archive\images_compressed\13cdd036-7605-4194-a0ec-29cee3f5e566.jpg" --top-n 6 --metric euclidean

# Recherche avec la distance Cosinus
python search_engine.py --query "dataset\archive\images_compressed\13cdd036-7605-4194-a0ec-29cee3f5e566.jpg" --top-n 6 --metric cosine
```

---

## 7. Ouvrir la présentation et la vidéo explicative (Windows)

```powershell
# Ouvrir la présentation PowerPoint (12 slides)
Start-Process ".\presentation_cbir_v2.pptx"

# Lire la vidéo explicative HD
Start-Process ".\video_explicative_cbir.mp4"
```

---

## 8. Commandes Git / GitHub

```powershell
# Vérifier l'état des fichiers modifiés
git status

# Récupérer les dernières modifications du dépôt (collaborateurs)
git pull origin main

# Ajouter, commiter et pousser vos modifications sur GitHub
git add .
git commit -m "Description de la modification"
git push origin main
```

---

## 9. Dépannage rapide (Windows PowerShell)

- **`streamlit` non reconnu dans PowerShell** : utilisez `python -m streamlit run app.py`, ou ajoutez le dossier `Scripts` au `PATH` utilisateur puis rouvrez PowerShell :
  ```powershell
  $scripts = "$env:APPDATA\Python\Python315\Scripts"
  $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
  if ($userPath -notlike "*$scripts*") {
      [Environment]::SetEnvironmentVariable("Path", "$userPath;$scripts", "User")
  }
  ```
- **Vérifier la syntaxe des fichiers Python** :
  ```powershell
  python -m py_compile features.py index_dataset.py search_engine.py app.py
  ```
