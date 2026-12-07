---
day: 73
generated_at: '2026-12-07T22:13:35.355833+00:00'
phase: Phase 9 — Embeddings & Retrieval / RAG Foundations
recap_summary: Explained Retrieval-Augmented Generation (RAG), detailing how retrieval,
  re-ranking, and hybrid search improve language models by providing up-to-date and
  relevant external information.
status: pending_review
title: 'Day 73: Advanced RAG: Re-Ranking and Hybrid Search'
topic_title: 'Advanced RAG: Re-Ranking and Hybrid Search'
---

Retrieval-Augmented Generation (RAG) connects a language model to external information sources. Traditional language models, like GPT-3 or Llama, generate answers only from patterns and facts present in their training data. Their knowledge is fixed at their training cutoff date. RAG adds a retrieval step: the system fetches relevant information before generating an answer.

**Retrieval** is the process of looking up information—such as paragraphs, documents, or database entries—that might help answer a specific question. **Augmentation** means extending the language model’s capabilities by adding this fetched evidence. This lets RAG systems provide flexible, accurate, and up-to-date responses, even on topics not well represented in the model’s original training data.

For example, a RAG system can pull the latest product specifications from a knowledge base when responding to a customer, instead of relying on outdated or missing model knowledge.

---

## The RAG Pipeline: Recall and Re-Rank

A typical RAG workflow involves three steps:

1. **Retrieve candidate documents**: Pull information from a database or set of files that might help answer the question.
2. **Re-rank the candidates** (optional): Sort the retrieved items to bring the most relevant to the top.
3. **Generate an answer**: Feed the top-ranked items as added context to the language model.

The retrieval step focuses on **recall**—finding as many possibly helpful candidates as possible, even if some aren't perfect matches.

**Re-ranking** is about sorting or filtering these results, ensuring the most relevant appear at the top.

Think of a library search: your first query gives you a list of potential books (recall). Next, you prioritize which ones best fit your topic (re-rank) before choosing what to read.

---

## Re-Ranking: Why and How

Retrieval results are not always ideal. Broad searches may return off-topic information. A **re-ranker** assigns a new score to each retrieved item, reflecting how closely it matches the question, and sorts the list accordingly.

Basic re-ranking might count keyword overlap with the question. More advanced re-rankers use compact neural networks (often called "cross-encoders"). These networks look at the question and the candidate text together, then produce a score indicating relevance.

**Example**:

Imagine your query is “steps for resetting a router.” The retrieval step returns:

- A: “To reset your router, press and hold the reset button for 10 seconds.”
- B: “Routers can be placed near windows for better signal.”
- C: “The new router model supports Wi-Fi 6.”

A good re-ranker will score A highest, since it directly answers the question. B and C discuss routers, but are less relevant.

---

## Hybrid Search: Mixing Keyword and Vector Retrieval

**Hybrid search** mixes two retrieval methods:

- **Keyword (Lexical) Search**: Finds documents that exactly match words in the query. This is how tools like `grep` or Elasticsearch work. It’s precise if your question contains distinctive terms, but it misses documents worded differently. For example, it will only find "router reset instructions" if those exact words appear.
  
- **Vector (Embedding) Search**: Uses dense numerical embeddings to capture the meaning of text. This retrieves documents that are semantically similar, even if words differ ("reboot modem" ≈ "reset router"). It covers cases keyword search can’t find, but may also pick up loosely related results if embedding quality is imperfect.

**Hybrid search** runs both methods and merges results—often by assigning scores and choosing the top-ranked items overall. This captures both precise word matches and semantically relevant paraphrases.

**Example:**

If a user asks, "How do I start over with my wireless box?"

- **Keyword search** might miss "reset router" if those words are absent from the query.
- **Vector search** can find "reset router" because it recognizes the semantic similarity.
- **Hybrid search** combines both, reducing the risk of empty or irrelevant results.

---

## Comparing Approaches: When to Use Re-Ranking and Hybrid Search

If you only use vectors, you avoid missing paraphrased answers, but sometimes general similarity brings in off-topic results—like router tips instead of reset instructions.

If you only use keywords, you miss results worded differently—"change password" and "update credentials" will not match.

**Re-ranking** is valuable when the retrieval step gathers plenty of candidates, but they aren’t equally good. It helps push the best matches to the top.

**Hybrid search** is useful when both word matching and semantic similarity are important. It is common in customer support, knowledge base search, and product queries, where users phrase questions in different ways.

**Tradeoffs:**

- Combining hybrid retrieval and re-ranking increases complexity and computational cost. Latency management becomes important.
- Neural re-rankers are powerful, but may require a GPU or optimized small models to avoid slow responses.
- Simpler methods (keyword-only or vector-only, heuristic re-ranking) are faster but less robust to variation in queries.

Most RAG systems retrieve widely using fast, broad search (using hybrid search when possible), then use either simple or neural re-ranking to choose the best context before generating an answer.

---

## Example Workflow: Retrieval, Re-Ranking, and Hybrid Search

Below is a minimal Python example. It uses `sklearn` to demonstrate embedding-based retrieval, simple re-ranking, and hybrid search by combining keyword and embedding results.

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Candidate texts ("documents")
documents = [
    "To reset your router, press and hold the reset button for 10 seconds.",
    "Routers can be placed near windows for better signal.",
    "The new router model supports Wi-Fi 6.",
    "To change your Wi-Fi password, use the settings page.",
    "Resetting the modem will clear all settings to defaults."
]

query = "How do I start over with my wireless box?"

# Step 1: Vector (embedding-based) retrieval using TF-IDF
vectorizer = TfidfVectorizer()
doc_vectors = vectorizer.fit_transform(documents)
query_vector = vectorizer.transform([query])
vector_similarities = cosine_similarity(query_vector, doc_vectors).flatten()

# Get top 3 vector matches
top_k_vec_idx = vector_similarities.argsort()[::-1][:3]
vector_candidates = [documents[i] for i in top_k_vec_idx]
vector_scores = [vector_similarities[i] for i in top_k_vec_idx]

print("Vector search candidates:")
for doc, score in zip(vector_candidates, vector_scores):
    print(f"{score:.2f}: {doc}")

# Step 2: Simple re-ranker using keyword overlap with the query
def keyword_overlap(query, doc):
    query_words = set(query.lower().split())
    doc_words = set(doc.lower().split())
    return len(query_words & doc_words)

reranked = sorted(
    zip(vector_candidates, vector_scores), 
    key=lambda x: keyword_overlap(query, x[0]), 
    reverse=True
)
print("\nAfter re-ranking by keyword overlap:")
for doc, score in reranked:
    print(f"{keyword_overlap(query, doc)} (overlap score): {doc}")

# Step 3: Hybrid search by merging keyword and vector search results
keyword_matches = [
    doc for doc in documents
    if any(word in doc.lower() for word in query.lower().split())
]
hybrid_set = set(vector_candidates) | set(keyword_matches)
print("\nHybrid search (union of keyword and vector search):")
for doc in hybrid_set:
    print(doc)
```

This workflow does the following:
- Uses embedding similarity (approximated with TF-IDF vectors) to find relevant candidates.
- Re-ranks candidates by counting keyword overlap with the query.
- Merges candidates from both keyword and embedding search for hybrid retrieval.

In production, systems use higher-quality embeddings (like those from transformer models) and more sophisticated re-rankers. But the core ideas—retrieval, re-ranking, and hybrid search—remain the same.

---

## Key Takeaways

- RAG connects language models to external data sources to enhance answer quality.
- Retrieval locates potentially helpful information from documents or databases before generating a response.
- Re-ranking orders retrieved items so the most relevant appear at the top, using heuristics or neural models.
- Hybrid search combines keyword and vector approaches to balance precision with semantic coverage.
- Combining broad retrieval and targeted re-ranking powers robust, modern RAG systems but may increase complexity.

## Try It Yourself

Create a small corpus of 5-10 short texts on a shared topic. Write a function that takes a query, retrieves the top 2 candidates using embedding similarity (e.g., TF-IDF), then re-ranks them by keyword overlap with the query. Print out the final top 2 texts and explain why they were ranked highest.

## Further Resources

- 🎥 [The Complete Guide to Hybrid Search in RAG (BM25 + Embeddings + Reranker)](https://www.youtube.com/watch?v=XvKiTfd6Xvo)
- 📄 [Advanced RAG: chunking, hybrid search, re‑ranking and evaluation](https://www.aimlquickpath.com/lessons/app-rag-advanced)
- 📄 [Advanced RAG Patterns](https://szaher.github.io/agentic/lesson/7/06-advanced-rag-patterns/)
- 📄 [Re‑ranking with cross‑encoders — Advanced RAG & Vector Databases](https://iamaestro.academy/en/courses/advanced-rag/3-2)
- 🎥 [Advanced RAG Systems: Scaling Retrieval‑Augmented Generation in Production](https://confpad.io/conferences/commit-your-code-2026/advanced-rag-systems-scaling-retrieval-augmented-generation-in-production)

---

**Coming up on Day 74:** Evaluating RAG Systems