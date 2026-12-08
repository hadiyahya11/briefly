# M2: Index and clustering, from articles to "stories"

> **In one sentence:** every article is turned into two kinds of vectors and stored in Qdrant, so we can (1) **search** the archive by meaning *and* by keywords (hybrid search, used later by the chat), and (2) **group** the last 36 hours of articles into *stories* covered by several outlets (clustering, used by the digest).

**Status:** done on 2026-12-08 · **Code:** `src/briefly/index/` (`store.py`, `__main__.py`), `src/briefly/cluster/` (`clustering.py`, `__main__.py`), helpers in `db.py` · **Run:** `python -m briefly.index [--rebuild | --search "query"]`, `python -m briefly.cluster [--topic ai] [--stats]`

---

## 1. Purpose: where it fits

```
SQLite articles ──► embed (FastEmbed) ──► Qdrant "articles" collection
 (M1)                 dense: bge-small (384-d)      │
                      sparse: BM25                   ├──► hybrid_search ──► M4 chat (background context)
                                                     │
                                                     └──► dense vectors of last 36 h
                                                            ──► agglomerative clustering
                                                            ──► rank by #sources ──► M3 digest
```

- **Clustering is Briefly's core feature.** "3 outlets covered this" is what makes a story important, and it lets the digest say where the sources agree or differ.
- **Hybrid search is the "R" in RAG for the chat.** When you ask about a story, the bot pulls related older articles as background.
- **SQLite stays the source of truth.** Qdrant is an *index* that can be rebuilt from SQLite at any time (`--rebuild`).

---

## 2. How it works

### Indexing (`index/store.py`)
- **`ensure_collection`** creates the collection `articles` with two named vectors:
  - `"dense"`: 384 dimensions, cosine;
  - `"text"`: sparse, with `Modifier.IDF`, so Qdrant computes BM25's IDF part itself.
- **`embedding_text(row)`** builds the text that gets embedded: the title plus the first 500 characters of the body. The lead paragraph says what the story is; the rest adds noise and costs time.
- **`index_pending(conn, client)`:**
  1. reads the articles with `embedded = 0`, in batches of 64;
  2. embeds them with **FastEmbed** (ONNX, CPU-only): `BAAI/bge-small-en-v1.5` for dense vectors, `Qdrant/bm25` for sparse ones;
  3. **upserts** the points into Qdrant (point id = SQLite id; payload = topic, source, published_at);
  4. **only then** marks the rows embedded.

  Because of that order, a crash in between just re-upserts the same ids next time, which is idempotent.
- **Models** are loaded once (`lru_cache`) and cached in `data/models`. The default temp folder gets cleaned, which would cause surprise re-downloads.

### Hybrid search (`hybrid_search`)
A single Qdrant `query_points` call runs two **prefetches**:
- dense top 50;
- sparse top 50.

Both use the same filter (topic, `since`, `exclude_ids`). The two lists are then fused with **Reciprocal Rank Fusion (RRF)**. A `mode` switch (`hybrid` / `dense` / `sparse`) exists to compare them and for demos.

The query side uses `query_embed`, because bge expects a "query:" style instruction for queries, unlike documents.

### Clustering (`cluster/clustering.py`)
`cluster_topic(conn, client, topic, now=…)`:
1. `db.articles_in_window`: the topic's articles from the last 36 h.
2. `load_vectors`: retrieves their **already stored** dense vectors from Qdrant, so nothing is re-embedded. Articles without a vector are skipped, with one warning.
3. `cluster_labels`: sklearn `AgglomerativeClustering(n_clusters=None, distance_threshold=0.20, metric="cosine", linkage="average")`.
4. `build_clusters`: turns the labels into `Cluster(topic, article_ids, sources, latest)`.
5. `rank_clusters`: sorts by **number of distinct sources**, then size, then most recent.

The CLI prints the ranked clusters with their titles. `--stats` prints percentiles of the pairwise distances, which is how the threshold was chosen.

---

## 3. Key decisions and trade-offs

| Decision | Why | Rejected alternative |
|---|---|---|
| **SQLite = truth, Qdrant = rebuildable index** | One source of truth. If the index breaks or the model changes, `--rebuild` regenerates it. | Store everything in Qdrant: payload queries are weaker, and there's no relational integrity. |
| **Local embedded Qdrant** | No server to run, it's just a folder, and the same API as Qdrant Cloud. | Qdrant server or Docker: more ops. Chroma or FAISS: no built-in sparse+dense hybrid with RRF. pgvector: needs Postgres. |
| **bge-small-en-v1.5 (384-d) via FastEmbed** | Strong on the MTEB leaderboard for its size, and fast on an Intel CPU with ONNX. No PyTorch, no GPU. | OpenAI or Gemini embedding APIs: cost, rate limits, network dependency. Larger models (bge-base/large): slower on CPU for a small gain. |
| **Hybrid = dense + BM25, fused with RRF** | Dense understands **paraphrases** ("post-quantum encryption" ≈ "quantum-safe cryptography"). BM25 nails **rare exact terms** (names like "Mendoza", tickers, model numbers). RRF combines the *ranks*, so there are no score scales to calibrate. | Dense only: misses names. BM25 only: misses meaning. Weighted score sum: dense and BM25 scores aren't comparable and need tuning. |
| **Title + 500-character lead** | The lead carries the "what happened". Full text adds noise and is slow. | Full text: better recall on details, but noisier vectors for clustering. |
| **Crash-safe ordering** (upsert, *then* mark embedded) | Worst case is a harmless re-upsert. | Mark first: a crash leaves articles marked embedded but missing from the index. |
| **Agglomerative clustering + distance threshold** | The number of stories per day is unknown. Most articles are singletons, and a threshold lets them stay alone. Works directly with cosine distance. | **k-means:** needs `k` and forces every article into a cluster. **DBSCAN/HDBSCAN:** good, but they label singletons as "noise" and need `min_samples`, which is awkward when a 2-article story matters. |
| **Average linkage** | The middle ground. | **Single:** "chains" A–B–C–D into one blob. **Complete:** too strict, splits a short wire item from a long analysis of the same event. **Ward:** Euclidean only. |
| **Threshold 0.20, precision-first** | A *wrong merge* corrupts the summary ("sources agree" about two different stories). A *missed merge* only drops one source. | 0.25 or more: more merges, but visible wrong ones (OpenAI ≠ Microsoft AI-law story, a Messi/Rice/Wales blob). |
| **Rank by distinct sources first** | 3 outlets covering a story > 1 outlet posting 3 updates. | By size: a liveblog with 5 updates would always win. |
| **Re-use stored vectors** | Clustering is instant, with no re-embedding. | Re-embedding on every run: slow and wasteful. |

---

## 4. Concepts and links

**Embeddings and semantic search**
- [What are embeddings? (Vicki Boykis, free book)](https://vickiboykis.com/what_are_embeddings/)
- [Sentence embeddings, an intro (Cohere LLM University)](https://cohere.com/llmu/sentence-word-embeddings)
- [BAAI/bge-small-en-v1.5 model card](https://huggingface.co/BAAI/bge-small-en-v1.5): note the query instruction.
- [MTEB leaderboard](https://huggingface.co/spaces/mteb/leaderboard): how embedding models are compared.
- [FastEmbed](https://qdrant.github.io/fastembed/): ONNX-based CPU embeddings.
- [Cosine similarity (Wikipedia)](https://en.wikipedia.org/wiki/Cosine_similarity)

**Vector databases and Qdrant**
- [Qdrant concepts: collections, points, payloads](https://qdrant.tech/documentation/concepts/)
- [Named vectors and sparse vectors](https://qdrant.tech/documentation/concepts/vectors/)
- [Qdrant local mode (Python client)](https://python-client.qdrant.tech/): `QdrantClient(path=...)`.
- [What is a vector database? (Pinecone)](https://www.pinecone.io/learn/vector-database/) and [HNSW explained](https://www.pinecone.io/learn/series/faiss/hnsw/): how approximate nearest-neighbour search works.

**Sparse retrieval, BM25 and hybrid search**
- [BM25 explained (Wikipedia: Okapi BM25)](https://en.wikipedia.org/wiki/Okapi_BM25) and [TF-IDF](https://en.wikipedia.org/wiki/Tf%E2%80%93idf)
- [Qdrant: hybrid search with the Query API](https://qdrant.tech/documentation/concepts/hybrid-queries/)
- [Qdrant article: BM42 / sparse vs dense](https://qdrant.tech/articles/sparse-vectors/)
- [Reciprocal Rank Fusion, the original paper (Cormack et al., 2009)](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)
- [Pinecone: hybrid search intro](https://www.pinecone.io/learn/hybrid-search-intro/)

**Clustering**
- [scikit-learn clustering overview, with a comparison of all the methods](https://scikit-learn.org/stable/modules/clustering.html): **start here**; the comparison figure is great.
- [Hierarchical (agglomerative) clustering in scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#hierarchical-clustering) and the [`AgglomerativeClustering` API](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.AgglomerativeClustering.html)
- [Linkage types compared (sklearn example)](https://scikit-learn.org/stable/auto_examples/cluster/plot_linkage_comparison.html)
- [Hierarchical clustering (Wikipedia)](https://en.wikipedia.org/wiki/Hierarchical_clustering): linkage criteria with formulas.
- Alternatives: [k-means](https://scikit-learn.org/stable/modules/clustering.html#k-means), [DBSCAN](https://scikit-learn.org/stable/modules/clustering.html#dbscan), [HDBSCAN](https://scikit-learn.org/stable/modules/clustering.html#hdbscan) ([how HDBSCAN works](https://hdbscan.readthedocs.io/en/latest/how_hdbscan_works.html))
- In industry: [BERTopic](https://maartengr.github.io/BERTopic/) (embeddings + UMAP + HDBSCAN for topics) and news "story clustering", also called *event detection* or *topic detection and tracking*.

**Evaluating clustering (coming in M3)**
- [Pairwise precision/recall and other clustering metrics (sklearn)](https://scikit-learn.org/stable/modules/clustering.html#clustering-performance-evaluation)

---

## 5. Results (real data)
- **Index:** 1,053 articles indexed. The first full index was 680 articles in 34 s on an Intel CPU.
- **Hybrid search examples:**
  - **"post-quantum encryption":** dense finds the article that never uses that exact phrase. **Paraphrase → dense helps.**
  - **"Mendoza":** BM25 finds exactly the 2 ESPN articles about the player, while dense returns vaguely sport-related articles. **Rare name → sparse wins.** Hybrid keeps the best of both.
- **Distances are compressed:** for bge-small, even *unrelated* articles in a topic sit at a median cosine distance of 0.44–0.50, and p1 ≈ 0.25–0.32. Same-story pairs sit below about 0.20.
- **Threshold sweep** on the 36-hour window (clusters / multi-source clusters / singleton share):

| Threshold | ai | science | sports |
|---|---|---|---|
| 0.15 | 78 / 5 / 92% | 70 / 1 / 97% | 99 / 6 / 92% |
| **0.20 (chosen)** | 77 / 5 / 91% | 69 / 1 / 97% | 94 / 7 / 86% |
| 0.23 | 76 / 5 / 89% | 69 / 1 / 97% | 88 / 10 / 82% |
| 0.25 | 75 / 6 / 88% | 69 / 1 / 97% | 79 / 12 / 75% |
| 0.30 | 67 / 7 / 79% | 65 / 2 / 92% | 60 / 13 / 62% |

- **Good clusters at 0.20:**
  - "NASA's first images from the Nancy Grace Roman telescope" (Guardian + BBC + 2 Phys.org);
  - "New York Times sues xAI over Grok" (Guardian + Verge, with very different wording);
  - "UK under-16 social media ban" (BBC ×2 + Guardian).
- **Wrong merges start at 0.23:** "Rodri Barça CL jigsaw" + "one flaw for every CL front-runner".
- **Missed merges at 0.20:** Seahawks–Cowboys (Guardian vs ESPN) only joins at 0.25.

## 6. Limitations and what I'd improve
- **The threshold was picked by eye on one day of data.** M3 adds an eval (LLM-labelled pairs with human spot-checks → pairwise precision/recall per threshold).
- **Low overlap between outlets:** science has only 1 multi-source story, so most digest items will be single-source. More feeds per topic would help more than tuning.
- **Topic-level clusters from a single outlet:** a series from ESPN, or "Ask HN" threads, can cluster together.
- **Lead-only embeddings** can miss that two articles share a story when their leads differ. An improvement: embed with title + LLM summary, or re-check borderline pairs with a cross-encoder.
- **Local Qdrant locks its folder,** so one process only. That's fine because the bot owns the client in M4; scaling up means switching to a Qdrant server.
- Clustering is recomputed from scratch each run, so story identity isn't stable across days (no "story tracking").

---

## 7. Quiz

Answer out loud before opening the answer.

**1. (Explain simply) What does M2 add to Briefly?**
<details><summary>Answer</summary>

It turns every article into numbers that capture its meaning (embeddings), stored in a vector database. That enables two things: **search** by meaning and keywords (so the chat can pull related older articles), and **grouping** recent articles about the same event from different outlets into "stories", so the digest can rank stories by how many outlets covered them and compare the coverage.
</details>

**2. What is an embedding, and why does cosine similarity measure "same meaning"?**
<details><summary>Answer</summary>

An embedding is a fixed-length vector (384 numbers here) produced by a model trained so that texts with similar meaning land close together. Cosine similarity measures the angle between two vectors, ignoring their length: 1 means same direction (very similar), and lower values mean more different. Cosine **distance** = 1 − similarity, which is what the clustering threshold uses.
</details>

**3. Why both dense and sparse vectors? Give an example where each wins.**
<details><summary>Answer</summary>

- **Dense** captures meaning, so it finds paraphrases: "post-quantum encryption" found an article that never used that phrase.
- **Sparse (BM25)** matches exact words weighted by rarity, so it nails names and rare terms: "Mendoza" returned exactly the 2 ESPN articles, while dense drifted to generic sports pieces.

Hybrid covers both failure modes.
</details>

**4. How does Reciprocal Rank Fusion work, and why not just add the scores?**
<details><summary>Answer</summary>

Each document gets Σ 1/(k + rank) over the lists it appears in (k ≈ 60). Documents ranked high in *both* lists win. It only uses **ranks**, because the scores aren't comparable: cosine is roughly 0–1, while BM25 is unbounded and depends on the query. Adding raw scores would need normalization and weight tuning; RRF needs none.
</details>

**5. Why is SQLite the source of truth and Qdrant only an index?**
<details><summary>Answer</summary>

The article data (text, URL, dates) belongs in a relational store with integrity constraints and easy queries. Vectors are *derived* data: if I change the embedding model or the index gets corrupted, `python -m briefly.index --rebuild` regenerates everything from SQLite. Point id = SQLite id links the two.
</details>

**6. In `index_pending`, why upsert to Qdrant *before* marking the rows embedded?**
<details><summary>Answer</summary>

For crash safety. If the process dies between the two steps:
- **Upsert first:** the rows are still `embedded = 0`, so the next run re-upserts the same ids. Upserts are idempotent, so nothing is lost.
- **Mark first:** a crash would leave rows marked as indexed that are missing from Qdrant, and they'd never be searchable.
</details>

**7. Why agglomerative clustering and not k-means?**
<details><summary>Answer</summary>

- k-means needs the number of clusters `k` up front, and the number of news stories changes every day.
- It forces every article into some cluster, while most articles are singletons.
- It's built on Euclidean means, while here the natural measure is cosine.

Agglomerative clustering with a **distance threshold** just says "articles closer than 0.20 belong together". Singletons stay alone, and the number of clusters falls out naturally.
</details>

**8. What do single, complete and average linkage mean, and why average?**
<details><summary>Answer</summary>

They define the distance between two *clusters*:
- **single** = the closest pair. It chains unrelated articles through intermediaries (A~B~C~D).
- **complete** = the farthest pair. It's too strict and splits real stories when one article is an outlier (a short wire item vs a long analysis).
- **average** = the mean of all pairs. It's robust to one odd pair without chaining.
</details>

**9. Why not DBSCAN or HDBSCAN?**
<details><summary>Answer</summary>

They are good options, since they don't need `k` and handle noise. But they label isolated points "noise" and need `min_samples`/`min_cluster_size`; a 2-article story is still a story for us. With a few hundred articles, agglomerative clustering with an interpretable distance threshold is simpler to reason about and tune. HDBSCAN (as in BERTopic) shines at larger scale or for topic modelling.
</details>

**10. How did you choose the threshold of 0.20, and why err towards precision?**
<details><summary>Answer</summary>

I printed the distance percentiles (`--stats`): p1 was about 0.25–0.31, so same-story pairs must be below that. I then swept 0.15–0.30 and inspected the clusters: at 0.20 all multi-source clusters were one story, and wrong merges started at 0.23. A wrong merge makes the LLM summarize two stories as one ("sources agree…"), which is a visible error. A missed merge only loses one source, which is invisible. The pick is provisional; M3 measures precision and recall on labelled pairs.
</details>

**11. Why rank clusters by distinct sources rather than size?**
<details><summary>Answer</summary>

Size can be inflated by one outlet posting several updates (a liveblog, a series). Coverage by **independent** outlets is a better signal of importance, and it's what enables the "where sources agree/differ" feature. Size and recency only break ties.
</details>

**12. (Code) In `cluster_topic`, some articles have no vector. What could go wrong, and how is it handled?**
<details><summary>Answer</summary>

If you dropped rows from the vector matrix but kept the full row list, the labels would be shifted onto the wrong articles, silently. The code filters to a `kept` row list (in order), stacks the vectors from `kept`, and passes `kept` to `build_clusters`, which also raises if the lengths differ. It logs one warning telling you to run `python -m briefly.index`.
</details>

**13. (Code) Why does `load_vectors` return a dict instead of a list?**
<details><summary>Answer</summary>

`client.retrieve` returns points in **any order** and simply leaves out missing ids. A list would make you assume the order and length match the request. A dict keyed by id lets the caller line up vectors with rows explicitly.
</details>

**14. (Code) `cluster_labels` handles 0 and 1 vectors without calling sklearn. Why?**
<details><summary>Answer</summary>

`AgglomerativeClustering` needs at least 2 samples and raises otherwise. A quiet topic or a narrow window can easily have 0 or 1 article, and that mustn't crash the daily digest. 0 → an empty array; 1 → label `[0]`, one singleton cluster.
</details>

**15. (Trade-off) Embedded local Qdrant vs a Qdrant server. What's the catch, and how do you design around it?**
<details><summary>Answer</summary>

Local mode is just a folder: zero ops and the same API. The catch is that it **locks the folder**, so only one client in one process at a time. A second CLI run while the bot is running gets "already accessed by another instance" (the CLIs catch it with a friendly message). Design: the bot process owns the single client, and its scheduled jobs reuse it. To scale to several processes, switch to a Qdrant server (the same code, with `QdrantClient(url=...)`).
</details>
