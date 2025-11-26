#!/usr/bin/env python3
"""
Daily AI Paper Landscape - Data Pipeline

Usage:
    python process_daily.py --date 2025-11-24
    python process_daily.py              # defaults to today's date (UTC)

This script:
  1. Fetches recent arXiv papers in AI-related categories.
  2. Filters them to the target date.
  3. Embeds title+abstract text with SentenceTransformers.
  4. Reduces embeddings to 2D (for visualization).
  5. Clusters papers into topics.
  6. Extracts clean keyword labels per cluster using an ML-specific allowlist.
  7. Writes a JSON file: data/YYYY-MM-DD.json

Dependencies (install once in your env):
    pip install \
        arxiv \
        sentence-transformers \
        scikit-learn \
        umap-learn \
        numpy \
        tqdm
"""

import argparse
import datetime as dt
import json
import logging
import os
from typing import List, Dict, Any, Optional, Set

import numpy as np
import arxiv
from tqdm import tqdm

from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    import umap
except ImportError:
    umap = None


# ---------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------

ARXIV_QUERY = "cat:cs.AI OR cat:cs.LG OR cat:stat.ML OR cat:cs.CL"
MAX_RESULTS = 500  # upper bound per run; we'll filter by date after
DEFAULT_OUTPUT_DIR = "data"
RANDOM_SEED = 42


# ---------------------------------------------------------------------
# ML keyword allowlist and denylist for cluster labeling
# ---------------------------------------------------------------------

# All lower-case; TfidfVectorizer lowercases by default.
ML_KEYWORD_ALLOWLIST: Set[str] = {
    # Architectures / model families
    "transformer", "transformers",
    "diffusion", "denoising", "flow matching",
    "mlp", "cnn", "convolutional", "gan", "variational", "vae",
    "graph neural network", "gnn", "graph neural networks",
    "recurrent", "lstm",
    "mixture of experts", "moe",
    "encoder", "decoder", "autoencoder", "autoencoders",
    "retrieval augmented", "rag",

    # Foundation / large models
    "foundation model", "foundation models",
    "large language model", "large language models",
    "llm", "llms", "vlm", "vlms",
    "vision language", "vision-language",

    # Learning paradigms
    "supervised", "unsupervised", "self supervised", "self-supervised",
    "semi supervised", "semi-supervised",
    "reinforcement", "offline rl", "online rl",
    "multi agent", "multi-agent", "meta learning", "meta-learning",
    "continual learning", "curriculum learning",
    "federated", "federated learning",

    # Tasks / problem types
    "classification", "regression", "segmentation", "detection",
    "generation", "text generation", "image generation",
    "reasoning", "code generation", "program synthesis",
    "summarization", "translation",
    "retrieval", "retrieval augmented",
    "question answering", "qa",
    "forecasting", "time series", "time-series",
    "anomaly detection", "outlier detection",
    "clustering", "embedding", "embeddings",
    "representation learning",

    # RL / agents
    "policy", "policy gradient", "q learning", "q-learning",
    "actor critic", "actor-critic",
    "reward", "credit assignment",
    "agent", "agents", "multi-agent", "multi agent",
    "planning", "model based", "model-based",

    # Safety / alignment / evaluation
    "alignment", "safety", "robustness", "fairness",
    "interpretability", "explainability", "calibration",
    "red teaming", "jailbreak", "jailbreaking",
    "evaluation", "benchmark", "benchmarks",

    # Optimization / objectives
    "optimization", "optimizer", "stochastic",
    "gradient", "stochastic gradient", "sgd", "adam",
    "regularization", "generalization", "convergence",
    "loss function", "objective", "likelihood",
    "bayesian", "variational inference",

    # Data modalities
    "vision", "image", "images", "video", "videos",
    "speech", "audio", "text", "multimodal", "multi modal", "multi-modal",
    "3d", "point cloud", "point clouds",

    # Domains / applications
    "medical", "clinical", "healthcare", "health care",
    "drug discovery", "molecule", "molecular", "chemical",
    "physics", "quantum", "astronomy",
    "finance", "financial",
    "robotics", "control",
    "recommender", "recommendation",

    # More mathy / theory
    "gaussian", "gaussian process", "gaussian processes",
    "entropy", "mutual information",
    "lower bounds", "upper bounds", "sample complexity",
    "theoretical", "provable",

    # Emerging-ish themes
    "tool use", "tool-use", "tool calling", "tool-calling",
    "workflow", "planner", "planning",
    "memory", "context window", "long context",
    "in context learning", "in-context learning",
    "preference optimization", "direct preference optimization",
    "dpo", "rlaif", "rlhf",
}

# Terms we never want as labels even if they sneak in as emergent bigrams.
EMERGENT_DENYLIST: Set[str] = {
    "existing", "introduce", "introduced", "free",
    "high", "order", "trained", "quality",
    "system", "systems",
}


# ---------------------------------------------------------------------
# Arg parsing / logging
# ---------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Daily AI Paper Landscape data pipeline")
    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="Target date (YYYY-MM-DD). Defaults to today's date in UTC.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to store JSON files (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--max-results",
        type=int,
        default=MAX_RESULTS,
        help=f"Max results to fetch from arXiv (default: {MAX_RESULTS})",
    )
    return parser.parse_args()


def get_target_date(date_str: Optional[str]) -> dt.date:
    if date_str:
        return dt.datetime.strptime(date_str, "%Y-%m-%d").date()
    # Default to today's date in UTC
    return dt.datetime.utcnow().date()


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )


# ---------------------------------------------------------------------
# Fetch + corpus building
# ---------------------------------------------------------------------

def fetch_papers_for_date(target_date: dt.date, max_results: int) -> List[arxiv.Result]:
    """
    Fetch a large-ish chunk of recent AI papers, then filter to the target date.
    """
    logging.info(f"Fetching up to {max_results} results from arXiv...")
    search = arxiv.Search(
        query=ARXIV_QUERY,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.SubmittedDate,
        sort_order=arxiv.SortOrder.Descending,
    )

    results_for_day: List[arxiv.Result] = []
    for result in search.results():
        published_date = result.published.date()
        if published_date == target_date:
            results_for_day.append(result)

    logging.info(f"Found {len(results_for_day)} papers for {target_date.isoformat()}")
    return results_for_day


def build_corpus_for_embeddings(papers: List[arxiv.Result]) -> List[str]:
    """
    Build text corpus for embeddings: title + abstract.
    """
    corpus = []
    for p in papers:
        text = (p.title or "") + "\n\n" + (p.summary or "")
        corpus.append(text.strip())
    return corpus


def build_corpus_for_keywords(papers: List[arxiv.Result]) -> List[str]:
    """
    Build text corpus for keyword extraction: titles only (less noisy than abstracts).
    """
    return [(p.title or "").strip() for p in papers]


# ---------------------------------------------------------------------
# Embeddings + dimensionality reduction
# ---------------------------------------------------------------------

def compute_embeddings(corpus: List[str]) -> np.ndarray:
    """
    Compute embeddings for each text using a SentenceTransformer model.
    """
    if not corpus:
        return np.zeros((0, 384))

    logging.info("Loading SentenceTransformer model...")
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    logging.info(f"Computing embeddings for {len(corpus)} texts...")
    embeddings = model.encode(
        corpus,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    return embeddings


def reduce_to_2d(embeddings: np.ndarray) -> np.ndarray:
    """
    Reduce embeddings to 2D for visualization.

    Preferred: UMAP
    Fallback: PCA (from sklearn)
    """
    if embeddings.shape[0] == 0:
        return np.zeros((0, 2))

    if umap is not None:
        logging.info("Reducing dimensionality with UMAP...")
        reducer = umap.UMAP(
            n_neighbors=15,
            min_dist=0.1,
            n_components=2,
            random_state=RANDOM_SEED,
        )
        coords = reducer.fit_transform(embeddings)
    else:
        logging.info("UMAP not installed, falling back to PCA...")
        from sklearn.decomposition import PCA
        pca = PCA(n_components=2, random_state=RANDOM_SEED)
        coords = pca.fit_transform(embeddings)

    return coords


# ---------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------

def choose_num_clusters(n_samples: int) -> int:
    """
    Heuristic: keep clusters between 2 and 15 depending on dataset size.
    """
    if n_samples <= 5:
        return 1
    return max(2, min(15, n_samples // 20 or 2))


def cluster_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """
    Cluster embeddings with KMeans, returning cluster labels per sample.
    """
    n_samples = embeddings.shape[0]
    if n_samples == 0:
        return np.array([])

    n_clusters = choose_num_clusters(n_samples)
    if n_clusters == 1:
        logging.info("Too few samples; assigning all to cluster 0.")
        return np.zeros(n_samples, dtype=int)

    logging.info(f"Clustering {n_samples} samples into {n_clusters} clusters...")
    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=RANDOM_SEED,
        n_init=10,
    )
    labels = kmeans.fit_predict(embeddings)
    return labels


# ---------------------------------------------------------------------
# TF-IDF + keyword extraction
# ---------------------------------------------------------------------

def make_tfidf_vectorizer(max_features: int = 4000) -> TfidfVectorizer:
    """
    Create a TF-IDF vectorizer tuned for ML paper titles.
    We rely on an allowlist later, so this just needs to be reasonable.
    """
    return TfidfVectorizer(
        max_features=max_features,
        stop_words="english",      # remove generic English glue words
        ngram_range=(1, 2),        # 1-grams and 2-grams
        min_df=2,                  # ignore terms appearing in only 1 doc
        max_df=0.4,                # ignore very common terms
        sublinear_tf=True,
    )


def extract_cluster_keywords(
    texts: List[str],
    labels: np.ndarray,
    max_features: int = 4000,
    top_k: int = 5,
    max_emergent_per_cluster: int = 2,
) -> Dict[int, List[str]]:
    """
    Extract top keyword labels per cluster using:
      - TF-IDF with English stopwords
      - ML_KEYWORD_ALLOWLIST as primary vocabulary
      - small number of high-scoring emergent bigrams (for new concepts)
      - contrastive scoring: cluster_tfidf - alpha * global_tfidf
      - preference for bigrams over unigrams

    Returns:
        {cluster_id: ["keyword1", "keyword2", ...], ...}
    """
    if len(texts) == 0 or labels.size == 0:
        return {}

    logging.info("Extracting cluster keywords with TF-IDF (allowlist + emergent)...")

    vectorizer = make_tfidf_vectorizer(max_features=max_features)
    X = vectorizer.fit_transform(texts)
    feature_names = np.array(vectorizer.get_feature_names_out())

    # Global term frequency (for contrastive scoring)
    global_tfidf = np.asarray(X.sum(axis=0)).ravel()

    # Document frequency (how many docs contain each term)
    df = np.asarray((X > 0).sum(axis=0)).ravel()

    cluster_keywords: Dict[int, List[str]] = {}
    unique_labels = sorted(set(labels.tolist()))

    alpha = 0.4  # how much to penalize globally common terms

    for cluster_id in unique_labels:
        idxs = np.where(labels == cluster_id)[0]
        if len(idxs) == 0:
            cluster_keywords[cluster_id] = []
            continue

        # Sum TF-IDF scores within the cluster
        cluster_tfidf = np.asarray(X[idxs].sum(axis=0)).ravel()

        # Contrastive score: high in cluster, low globally
        scores = cluster_tfidf - alpha * global_tfidf

        # Boost bigrams slightly to prefer phrases like "flow matching"
        is_bigram = np.array([" " in term for term in feature_names])
        scores = scores * (1.5 * is_bigram + 1.0 * (~is_bigram))

        # Sort indices by score descending
        sorted_indices = scores.argsort()[::-1]

        allowlist_terms: List[str] = []
        emergent_terms: List[str] = []
        seen_terms: Set[str] = set()

        for idx in sorted_indices:
            term = feature_names[idx]
            term = term.strip().lower()

            # Basic filters
            if len(term) < 5:  # drop super-short noise like "order", "lower"
                continue
            if term in seen_terms:
                continue

            # Require term to appear in at least 2 docs overall (df >= 2)
            if df[idx] < 2:
                continue

            # Decide whether term is from allowlist or emergent
            in_allowlist = term in ML_KEYWORD_ALLOWLIST
            is_emergent_candidate = (
                not in_allowlist
                and " " in term                             # bigram
                and term not in EMERGENT_DENYLIST
            )

            # Skip terms that are neither in allowlist nor emergent candidates
            if not in_allowlist and not is_emergent_candidate:
                continue

            # Record term in appropriate bucket
            if in_allowlist:
                allowlist_terms.append(term)
            elif is_emergent_candidate and len(emergent_terms) < max_emergent_per_cluster:
                emergent_terms.append(term)

            seen_terms.add(term)

            # Stop if we already have enough terms total
            if len(allowlist_terms) + len(emergent_terms) >= top_k:
                break

        # Final ordering: allowlist first, then emergent
        labels_for_cluster = allowlist_terms + emergent_terms
        cluster_keywords[cluster_id] = labels_for_cluster

    return cluster_keywords


# ---------------------------------------------------------------------
# JSON building / saving
# ---------------------------------------------------------------------

def build_json(
    target_date: dt.date,
    papers: List[arxiv.Result],
    coords: np.ndarray,
    labels: np.ndarray,
    cluster_keywords: Dict[int, List[str]],
) -> Dict[str, Any]:
    """
    Build the JSON structure to be saved.
    """
    logging.info("Building JSON structure...")
    data: Dict[str, Any] = {
        "date": target_date.isoformat(),
        "papers": [],
        "clusters": [],
    }

    # Build paper entries
    for i, p in enumerate(papers):
        x, y = float(coords[i, 0]), float(coords[i, 1])
        cluster_id = int(labels[i]) if labels.size > 0 else 0

        paper_entry = {
            "id": p.get_short_id(),
            "arxiv_id": p.entry_id,
            "title": p.title,
            "abstract": p.summary,
            "authors": [a.name for a in p.authors],
            "published": p.published.isoformat(),
            "primary_category": p.primary_category,
            "categories": list(p.categories),
            "position": {"x": x, "y": y},
            "cluster": cluster_id,
            # Placeholders for future fields:
            # "summary": "...",
            # "neighbors": [...],
        }

        data["papers"].append(paper_entry)

    # Build cluster metadata entries
    for cluster_id, keywords in cluster_keywords.items():
        cluster_entry = {
            "id": int(cluster_id),
            "keyword_labels": keywords,
            # Placeholder for future:
            # "llm_label": "Diffusion for 3D video", ...
        }
        data["clusters"].append(cluster_entry)

    return data


def save_json(output_dir: str, target_date: dt.date, payload: Dict[str, Any]) -> str:
    os.makedirs(output_dir, exist_ok=True)
    filename = f"{target_date.isoformat()}.json"
    path = os.path.join(output_dir, filename)

    logging.info(f"Saving JSON to {path}")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    return path


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    setup_logging()
    args = parse_args()

    target_date = get_target_date(args.date)
    logging.info(f"Running pipeline for date: {target_date.isoformat()}")

    # 1. Fetch papers
    papers = fetch_papers_for_date(target_date, max_results=args.max_results)
    if not papers:
        logging.warning("No papers found for this date. Exiting.")
        return

    # 2. Build corpora
    corpus_for_embeddings = build_corpus_for_embeddings(papers)
    corpus_for_keywords = build_corpus_for_keywords(papers)

    # 3. Compute embeddings
    embeddings = compute_embeddings(corpus_for_embeddings)

    # 4. Reduce to 2D
    coords = reduce_to_2d(embeddings)

    # 5. Cluster
    labels = cluster_embeddings(embeddings)

    # 6. Cluster keywords (using titles)
    cluster_keywords = extract_cluster_keywords(corpus_for_keywords, labels)

    # 7. Build JSON
    payload = build_json(target_date, papers, coords, labels, cluster_keywords)

    # 8. Save JSON
    save_json(args.output_dir, target_date, payload)

    logging.info("Done.")


if __name__ == "__main__":
    main()
