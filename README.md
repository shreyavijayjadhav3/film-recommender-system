# 🎬 Movie Recommender System — Machine Learning Project

> *A content-based movie recommendation engine built with NLP and cosine similarity, deployed as an interactive web app using Streamlit — with live movie posters powered by the TMDb API.*

---

## 📌 Overview

This project builds a **content-based filtering** recommender system that suggests 5 movies similar to any movie selected by the user. The system constructs a unified "tag" for each movie using its overview, genres, keywords, top cast, and director — then computes similarity between movies using **cosine similarity** on vectorized tags.

The final model is deployed as a clean, interactive **Streamlit web app** that fetches live movie posters from The Movie Database (TMDb) API.

---

## 🗂️ Project Structure

```
movie-recommender-system/
│
├── movie_recommender_system.ipynb   # Full ML pipeline — data prep, NLP, model building
├── app.py                           # Streamlit web application
├── movies.csv                       # Raw movies dataset (19 columns)
├── movies.pkl                       # Serialized cleaned movie DataFrame
├── movie_dict.pkl                   # Serialized movie dictionary for app use
├── similarity.pkl                   # Precomputed cosine similarity matrix
└── README.md
```

> ⚠️ `similarity.pkl` is not included in this repo due to file size. Run the notebook to regenerate it.

---

## 🛠️ Tools & Technologies

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Wrangling-green?logo=pandas)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?logo=scikit-learn)
![NLTK](https://img.shields.io/badge/NLTK-NLP%20Stemming-yellow)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-red?logo=streamlit)
![TMDb API](https://img.shields.io/badge/TMDb%20API-Movie%20Posters-01b4e4)

---

## ⚙️ How It Works — ML Pipeline

### Step 1 — Data Loading & Merging
Two datasets are loaded and merged on `title`:
- `movies.csv` — 4,809 movies with 19 feature columns (genres, keywords, overview, cast, crew, etc.)
- `credits.csv` — cast and crew details per movie

The merged dataframe has **4,809 rows × 23 columns**.

### Step 2 — Feature Selection
Out of 23 columns, only 7 are retained that meaningfully contribute to tag construction:

| Column | Contribution |
|---|---|
| `movie_id` | Unique identifier for TMDb API calls |
| `title` | Display name |
| `overview` | Plot summary |
| `genres` | Genre labels |
| `keywords` | Thematic keywords |
| `cast` | Top 3 actors |
| `crew` | Director name |

### Step 3 — Data Cleaning & Parsing
- JSON-like string columns (`genres`, `keywords`, `cast`, `crew`) are parsed using `ast.literal_eval` and converted into clean Python lists
- **Cast** is limited to the **top 3 actors** per movie
- **Crew** is filtered to extract only the **Director**
- Spaces within multi-word names are removed (e.g., `"Sam Worthington"` → `"SamWorthington"`) to prevent false matches during vectorization
- Null values and duplicates confirmed as zero after cleaning

### Step 4 — Tag Engineering
A new `tags` column is created by concatenating overview, genres, keywords, cast, and crew into a single string per movie. This becomes the core NLP input.

```python
movies['tags'] = movies['overview'] + movies['genres'] + movies['keywords'] + movies['cast'] + movies['crew']
```

### Step 5 — NLP: Stemming
All tags are lowercased and passed through **Porter Stemmer** (via NLTK) to reduce words to their root form — ensuring `"loved"`, `"loving"`, and `"love"` all match.

### Step 6 — Vectorization
Tags are transformed into numerical vectors using **CountVectorizer** with a vocabulary cap of **5,000 features** and English stop words removed. This produces a sparse matrix of shape `(4809, 5000)`.

### Step 7 — Cosine Similarity
**Cosine similarity** is computed across all movie vectors to produce a `4809 × 4809` similarity matrix. For any given movie, the top 5 most similar movies are returned by sorting this matrix.

### Step 8 — Serialization
The cleaned movie DataFrame and similarity matrix are serialized using `pickle` and exported as:
- `movies.pkl` / `movie_dict.pkl` — for the Streamlit app to load movies
- `similarity.pkl` — precomputed similarity scores for instant recommendations

---

## 🌐 Streamlit Web App (`app.py`)

The app loads the pickled model artifacts and provides a simple dropdown interface:

1. User selects a movie from the dropdown (4,809 options)
2. Clicks **"Show Recommendations"**
3. App returns the **top 5 similar movies** with their **live posters** fetched from the TMDb API

```bash
# Run the app locally
streamlit run app.py
```

The TMDb API call uses each movie's `movie_id` to fetch the poster path:
```
https://api.themoviedb.org/3/movie/{movie_id}?api_key=YOUR_KEY
```

---

## 🚀 Getting Started

```bash
# 1. Clone the repository
git clone https://github.com/jadhavshreya03pune/movie-recommender-system.git
cd movie-recommender-system

# 2. Install dependencies
pip install pandas numpy scikit-learn nltk streamlit requests

# 3. Run the Jupyter notebook to generate similarity.pkl
jupyter notebook movie_recommender_system.ipynb

# 4. Launch the Streamlit app
streamlit run app.py
```

> Make sure `movies.pkl`, `movie_dict.pkl`, and `similarity.pkl` are in the same directory as `app.py` before launching.

---

## 📁 Dataset

This project uses the [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) available on Kaggle, consisting of two files — `movies.csv` and `credits.csv`.

---

## 👤 Author

**Shreya Jadhav**
Data Analyst | ML Enthusiast | Turning data into decisions.

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?logo=linkedin)](https://www.linkedin.com/in/jadhavshreya03pune/)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black?logo=github)](https://github.com/jadhavshreya03pune)

---

*Pick a movie. Discover five more. That's the magic of content-based filtering.* 🍿
