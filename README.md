
# Beyond Similarity: Geometric Structure and Retrieval in Text Embedding Spaces

**An experimental study of EmbeddingGemma, representation geometry, and information retrieval.**

This repository contains the code, experiments, and analysis for the pre-thesis research project **Beyond Similarity: Geometric Structure and Retrieval in Text Embedding Spaces**.

The project investigates how the geometric structure of text embedding spaces influences retrieval quality. Using Google's **EmbeddingGemma** as the primary embedding model, we study the effects of dimensionality, global representation geometry, clustering, diversity-aware reranking, and paraphrase consistency on information retrieval.

The central question is:

> Beyond pairwise semantic similarity, what geometric properties of an embedding space influence which documents are retrieved, how diverse the results are, and how robust retrieval remains under changes in query wording?

---

## Research Overview

Dense retrieval typically represents a query and a collection of passages as vectors, then ranks passages using cosine similarity or another similarity function.

However, retrieval quality is influenced by more than the similarity between an individual query and passage. The distribution of embeddings, relationships among neighbouring representations, dimensionality, and redundancy among retrieved passages can also affect the final ranking.

This project explores these aspects through four main directions:

1. **Matryoshka Representation Learning:** How does truncating embedding dimensions affect retrieval quality and neighbourhood structure?
2. **Clustering and Geometric Interpretability:** Do geometrically formed clusters correspond to distinguishable lexical patterns?
3. **Orthogonal Residual Reranking:** Can removing already represented directions from a query embedding improve retrieval diversity without sacrificing relevance?
4. **SOS-Inspired Consistency:** Can preserving relationships between query paraphrases improve retrieval robustness?

We also examine the geometric regularization used in EmbeddingGemma and relate it to Global Orthogonal Regularization (GOR) and Second-Order Similarity Regularization (SOSNet).

## Model

The primary model used in this study is [EmbeddingGemma](https://huggingface.co/google/embeddinggemma-300m), a lightweight text embedding model developed by Google.

Relevant characteristics include:

- Approximately 308M parameters.
- 768-dimensional output embeddings.
- Bidirectional encoder architecture based on Gemma 3.
- Mean pooling followed by two projection layers.
- Matryoshka representations supporting 128, 256, 512, and 768 dimensions.
- Task-conditioned input formatting for queries and passages.

The model is used to investigate the relationship between representation geometry and downstream retrieval behaviour.

For more information, see the [official EmbeddingGemma paper](https://arxiv.org/abs/2509.20354).

---

## Experiments

### 1. Basic Embedding Experiments

This part investigates the properties of EmbeddingGemma representations and their behaviour in retrieval settings.

The experiments provide the foundation for studying dimensionality, similarity distributions, and the geometric structure of the embedding space.

**Directory:** `basic-experiments/`

### 2. Matryoshka Dimensions and Retrieval Geometry

EmbeddingGemma supports truncated representations of different dimensions. We evaluate retrieval performance using 128D, 256D, 512D, and 768D embeddings.

The experiments examine:

- Retrieval performance under dimensionality reduction.
- Prefix dimensions versus alternative coordinate selections.
- Random-coordinate and last-coordinate comparisons.
- Query-level variation when increasing embedding dimensions.
- Neighbourhood overlap between truncated and full-dimensional retrieval results.
- Similarity distributions for positive passages, random negatives, and hard negatives.
- Positive-versus-random-negative similarity margins.

**Selected nDCG@10 results**

| Dataset | 128D | 256D | 512D | 768D |
|---|---:|---:|---:|---:|
| ArguAna | 0.5866 | 0.6327 | 0.6418 | 0.6442 |
| SciFact | 0.7615 | 0.7818 | 0.7874 | 0.7921 |
| FiQA | 0.3916 | 0.4363 | 0.4644 | 0.4739 |

The results show that smaller representations preserve useful retrieval quality, although later dimensions continue to contribute to performance.

**Directory:** `basic-experiments/`

### 3. Clustering and Lexical Interpretability

This experiment studies whether the geometric clusters formed by text embeddings can be interpreted through lexical features.

The experimental pipeline consists of:

1. Embedding passages from ArguAna, SciFact, and FiQA.
2. Applying K-means clustering to the resulting representations.
3. Extracting TF-IDF features from the passages.
4. Training decision trees to predict cluster assignments.
5. Comparing classification accuracy and macro-F1 against majority-class baselines.
6. Evaluating cluster separation using silhouette scores.

An important observation is that geometric separation and lexical predictability are not equivalent. Clusters with higher silhouette scores do not necessarily have labels that are easier to predict from sparse lexical features.

**Directory:** `clustering-and-diversity/`

### 4. Orthogonal Residual Reranking (ORR)

Dense retrieval can return passages that are highly similar to one another. Although these passages may be relevant, they can contain overlapping information.

We investigate **Orthogonal Residual Reranking (ORR)** as a geometric approach to reducing redundancy.

Instead of directly penalizing similarity to previously selected passages, ORR removes the components of the query representation explained by the directions of already selected documents.

For a normalized query vector $q$ and an orthonormal basis $U_k$ formed from selected document directions, the residual query is:

$$
r_k = q-U_kU_k^\top q.
$$

Candidate passages are then scored using their alignment with the normalized residual:

$$
s_{\mathrm{ORR}}(d_j)
=
\frac{d_j^\top r_k}{\|r_k\|}.
$$

The study evaluates:

- Pure Orthogonal Residual Reranking.
- A hybrid ORR scoring strategy.
- Maximal Marginal Relevance (MMR).
- Original dense cosine retrieval as the baseline.

All methods use a common top-100 dense-cosine candidate pool and produce a final top-20 ranking.

**Selected nDCG@10 results**

| Dataset | Dense | MMR | Pure ORR | Hybrid ORR |
|---|---:|---:|---:|---:|
| ArguAna | **0.4785** | 0.4500 | 0.2136 | 0.2050 |
| SciFact | **0.7887** | 0.7462 | 0.7210 | 0.7325 |
| FiQA | **0.4726** | 0.4361 | 0.3855 | 0.4020 |

ORR consistently reduces pairwise cosine similarity among the top-ranked passages, but this reduction comes with a loss in retrieval relevance.

This highlights an important distinction: **lower redundancy does not necessarily imply better retrieval quality.**

The experiments also include a qualitative analysis of an ArguAna query concerning international aid and freedom of speech in Rwanda, illustrating how diversity-oriented reranking can promote broadly related passages at the expense of query-specific evidence.

**Directory:** `orr/`

### 5. SOS-Inspired Consistency for Text Retrieval

SOSNet introduces second-order similarity regularization for local image descriptors. Its central idea is to preserve relationships among neighbouring representations, rather than considering only individual positive and negative pairs.

We investigate whether a related idea can be adapted to text retrieval.

Unlike image patches, queries and passages have different semantic roles. Therefore, we explore consistency between **same-role query views**, using paraphrases of the original queries.

Two consistency objectives are investigated:

**Query relational consistency**

Preserves relationships between neighbouring queries and their paraphrases:

$$
R_Q =
\frac{1}{N}
\sum_i
\frac{1}{|\mathcal{N}(i)|}
\sum_{j\in\mathcal{N}(i)}
\left[
\operatorname{sim}(q_i,q_j)
-
\operatorname{sim}(q_i',q_j')
\right]^2.
$$

**Retrieval-profile consistency**

Preserves the similarity profiles of original and paraphrased queries over shared candidate passages:

$$
R_{\mathrm{profile}} =
\frac{1}{N}
\sum_i
\frac{1}{|\mathcal{C}_i|}
\sum_{p\in\mathcal{C}_i}
\left[
\operatorname{sim}(q_i,p)
-
\operatorname{sim}(q_i',p)
\right]^2.
$$

The experiment uses 76 ArguAna queries. Query paraphrases are generated using Groq's API with the `openai/gpt-oss-120b` model.

We compare six training variants:

- Original-query NCE.
- NCE with paraphrase augmentation.
- NCE with query relational consistency.
- NCE with retrieval-profile consistency.
- NCE with both consistency objectives.
- NCE with direct query-paraphrase alignment as a control.

**Results**

| Method | Original-query score | Paraphrase-query score |
|---|---:|---:|
| Zero-shot | **0.4544** | **0.4680** |
| Original-query NCE | 0.3344 | 0.1132 |
| NCE + paraphrase augmentation | 0.3498 | 0.1658 |
| Query relational consistency | 0.3411 | 0.2188 |
| Retrieval-profile consistency | 0.3374 | 0.2447 |
| Both consistency objectives | 0.3378 | **0.2483** |
| Direct alignment | 0.3408 | 0.1644 |

The consistency objectives improve paraphrase-query performance relative to the trained augmentation-only control. However, all trained variants remain below the zero-shot baseline.

These results motivate further investigation into how consistency regularization can be introduced without damaging the pretrained retrieval geometry.

**Directory:** `sosnet-paraphrase/`

---

## Datasets and Evaluation

The experiments use the following retrieval datasets:

| Dataset | Domain / Task |
|---|---|
| ArguAna | Argument retrieval |
| SciFact | Scientific claim verification |
| FiQA / FiQA2018 | Financial question answering and retrieval |
| CodeSearchNet-Python | Code search and retrieval |

Evaluation includes:

- nDCG@10 for ranking quality.
- Recall@10 and Recall@100 for retrieval coverage.
- Top-k neighbourhood overlap.
- Pairwise cosine similarity among retrieved passages.
- Silhouette scores for clustering.
- Accuracy and macro-F1 for lexical cluster prediction.
- Positive-versus-negative similarity margins.

The experiments use dataset relevance judgments where applicable. A relevance label of 0 indicates that a passage is not labelled relevant by the supplied judgments; it should not automatically be interpreted as proof that the passage is semantically unrelated.

---

## Repository Structure

The repository is organized into the following main experiment directories:

```text
embeddinggemma-analysis/
│
├── basic-experiments/
│   └── Experiments on EmbeddingGemma representations
│
├── clustering-and-diversity/
│   └── Clustering and lexical interpretability experiments
│
├── orr/
│   └── Orthogonal Residual Reranking experiments
│
├── sosnet-paraphrase/
│   └── SOS-inspired paraphrase consistency experiments
│
├── pre_thesis_report.pdf
├── pre_thesis_presentation.pdf
└── README.md
```

The directories contain the corresponding experimental implementations and analysis. Refer to the notebooks and scripts within each directory for the specific experimental workflow.

---

## Running the Experiments

The repository contains separate experimental implementations rather than a single end-to-end application.

A general Python environment with the relevant scientific computing and machine learning libraries is required. The exact dependencies may differ across experiment directories.

A typical starting point is:

```bash
git clone https://github.com/combinoob/embeddinggemma-analysis.git

cd embeddinggemma-analysis
```

Explore the relevant experiment directory and its notebooks or scripts to identify the required dependencies and execution order.

For experiments involving external model or API access, configure the required credentials locally. Do not commit API keys, tokens, or other secrets to the repository.

---

## Research Documents

The repository also includes the project documents:

- **[Pre-Thesis Report](pre_thesis_report.pdf)** — Detailed methodology, mathematical formulation, experimental results, and discussion.
- **[Pre-Thesis Presentation](pre_thesis_presentation.pdf)** — Presentation summarizing the motivation, methods, and experimental findings.

The report is the primary reference for the experimental setup and numerical results.

---

## Key Observations

The experiments suggest several broader observations:

1. **Dimensionality and retrieval:** Matryoshka prefixes preserve substantial retrieval quality, but the contribution of later dimensions remains important and varies across queries.

2. **Geometry and interpretability:** Geometric cluster separation does not necessarily correspond to lexical interpretability.

3. **Diversity and relevance:** Reducing similarity among retrieved passages can also remove query-specific evidence. Diversity should not be optimized independently of relevance.

4. **Second-order consistency:** Preserving relationships between query paraphrases can improve robustness relative to certain trained controls, but the current fine-tuning setup does not outperform the zero-shot model.

Overall, the findings suggest that geometric regularization and retrieval objectives must be designed together. A representation that is more diverse or more consistent is not automatically a better retrieval representation.

---

## References

1. Schechter Vera, H., Dua, S., et al. (2025). [EmbeddingGemma: Powerful and Lightweight Text Representations](https://arxiv.org/abs/2509.20354).

2. Zhang, B., Moiseev, F., Ainslie, J., et al. (2025). [Encoder-Decoder Gemma: Improving the Quality-Efficiency Trade-off via Adaptation](https://arxiv.org/abs/2504.06225).

3. Tay, Y., Dehghani, M., Tran, V. Q., et al. (2023). [UL2: Unifying Language Learning Paradigms](https://arxiv.org/abs/2205.05131).

4. Kusupati, A., Bhatt, G., Rege, A., et al. (2022). [Matryoshka Representation Learning](https://arxiv.org/abs/2205.13147).

5. Zhang, X., Yu, F. X., Kumar, S., and Chang, S. (2017). [Learning Spread-out Local Feature Descriptors](https://arxiv.org/abs/1708.06320).

6. Tian, Y., Fan, B., and Wu, F. (2019). [SOSNet: Second Order Similarity Regularization for Local Descriptor Learning](https://arxiv.org/abs/1904.05019).

7. Wortsman, B., Ilharco, G., Gadre, S. Y., et al. (2022). [Model Soups: Averaging Weights of Multiple Fine-Tuned Models Improves Accuracy without Increasing Inference Time](https://proceedings.mlr.press/v162/wortsman22a.html).

---

## Author

**Nirjhar Nath**

Pre-Thesis Research Project

**Advisor:** Pranabendu Misra

---

## Acknowledgements

This work was carried out as part of a pre-thesis research project. The study builds on the EmbeddingGemma model and prior work on representation learning, geometric regularization, metric learning, and information retrieval.
