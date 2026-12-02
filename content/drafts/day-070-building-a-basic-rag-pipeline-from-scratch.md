---
day: 70
generated_at: '2026-12-02T06:15:48.582717+00:00'
phase: Phase 9 — Embeddings & Retrieval / RAG Foundations
recap_summary: Explained Retrieval-Augmented Generation (RAG) pipelines, detailing
  their steps from building a document collection and embeddings to retrieving relevant
  content and generating grounded answers, with a focus on how embeddings and cosine
  similarity enable effective document matching.
status: pending_review
title: 'Day 70: Building a Basic RAG Pipeline From Scratch'
topic_title: Building a Basic RAG Pipeline From Scratch
---

## What Is a RAG Pipeline?

A Retrieval-Augmented Generation (RAG) pipeline is an AI system that combines two abilities: searching through a collection of information, and using that information to generate a detailed, relevant answer.

Picture a librarian (retrieval) helping an author (generation). When given a question, the librarian finds the most relevant pages from a set of books. The author then reads those pages to write an answer specifically for that question.

A pure language model (like GPT-3 or Llama) generates answers based only on what it "remembers" from its training data. A RAG system, in contrast, looks up new information from a custom library before answering. This makes RAG much more flexible and up-to-date.

## How Retrieval-Augmented Generation Works: Step By Step

A RAG pipeline has several steps:

1. **Collecting Knowledge Data**  
   Gather the set of documents the AI will search—web pages, PDFs, manuals, or any text you want it to reference.

2. **Representing That Data for Search**  
   Convert each document, or chunk of text, into a numerical "fingerprint" (embedding). This lets the computer compare their meanings efficiently. It's like giving every book a color code based on its subject, so similar books end up together.

3. **Retrieving Relevant Chunks**  
   When a user asks a question, the system turns the question into its own "fingerprint." It then compares this fingerprint to those of all the documents, pulling out the closest matches. This is like telling the librarian your question, and the librarian heading straight to the closest-matching shelves.

4. **Generating the Answer**  
   The system gives the retrieved document snippets—plus the original question—to a language model. The model then writes an answer using this information, not relying on its general knowledge.

This process grounds the answer in the latest or most specific data you provide, rather than relying on whatever the model happened to learn earlier.

## Deep Dive: Embeddings and Searchable Representations

Computers can't naturally compare meanings—they compare words. **Embeddings** solve this by turning chunks of text into points (vectors) in a multi-dimensional space, where each dimension is a number capturing an aspect of the text’s meaning. Texts with similar meaning end up close together in this space, even if they use different words.

Think of each sentence as a flavor. To compare flavors, you might make a recipe for each: how much sweet, spicy, or bitter is in it. Every recipe (ingredient amounts) is a vector. Sentences about the same topic have similar "flavor vectors."

When the AI embeds both questions and documents, it can quickly find which documents are closest in flavor to the question.

A quick reminder on **vectors**: A vector is just a list of numbers, like `[0.5, 0.2, -1.0]`. Each number is a coordinate; vectors close together mean similar content.

**Cosine similarity** is a way to measure how similar two vectors are. It looks at the angle between them: if the angle is small (near zero), they're considered similar; if it's large (near 180 degrees), they're very different.

## Full Process Example: RAG on a Simple Text Collection

Let's see a minimal example using Python. We’ll need:
- A few sample documents.
- An embedding model (`sentence-transformers` from Hugging Face).
- A way to find the most similar document (cosine similarity).
- A simple answer generator (here, just outputting the matched document).

**Setup (install dependencies):**
```python
# Install these if you haven't:
# pip install sentence-transformers numpy
```

**Example Code:**
```python
from sentence_transformers import SentenceTransformer
import numpy as np

# 1. Knowledge base: a few short documents.
documents = [
    "The sun is a star at the center of the solar system.",
    "Photosynthesis is the process by which plants make food from sunlight.",
    "Mars is the fourth planet from the sun and is known as the red planet.",
    "A black hole is a region of space where gravity is extremely strong."
]

# 2. Load an embedding model.
model = SentenceTransformer('all-MiniLM-L6-v2')

# 3. Embed each document.
doc_embeddings = model.encode(documents)

# 4. User question.
query = "What is at the center of our solar system?"

# 5. Embed the question.
query_embedding = model.encode([query])[0]

# 6. Find the most similar document using cosine similarity.
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

similarities = [cosine_similarity(query_embedding, emb) for emb in doc_embeddings]
best_doc_idx = np.argmax(similarities)
best_doc = documents[best_doc_idx]

# 7. Generate a response: combine question and best-matching document.
answer = f"Question: {query}\nBased on the facts: {best_doc}"

print(answer)
```

What’s happening here:
- The script turns the documents into embeddings (step 3).
- It embeds the user’s question (step 5).
- It finds the most similar document by comparing embeddings (step 6).
- It creates a basic answer by putting the question and best-matching document together (step 7).

A full RAG system would pass several retrieved documents, along with the question, into a large language model for a more natural answer. This example shows all the core steps: chunking, embedding, retrieval, and grounding the answer in the found text.

## Limitations: When RAG Works—and When It Doesn't

RAG works best when:
- The answer can be found in the provided documents.
- The documents are clear and specific.

RAG **can't**:
- Answer questions using knowledge outside its provided data.
- Fill in missing facts or invent new information.
- Understand images, tables, or non-text data unless you add special tools.
- Resolve ambiguous queries if nothing similar exists in the data.

RAG also does **not**:
- Learn from new questions automatically. You must update its documents and embeddings to add new knowledge.
- Remember previous questions or keep context beyond the current request.
- Improve poor documents; if your data is low-quality or out of date, your answers will be too.

RAG helps language models search and cite information, but it doesn't think or understand like a human. Its power depends entirely on the quality, coverage, and freshness of your knowledge library.

---

## Key Takeaways

- RAG combines information retrieval with AI generation for grounded, up-to-date answers.
- Embeddings represent text meaning as vectors, allowing semantic similarity comparisons.
- Cosine similarity measures how closely a query and document relate in embedding space.
- RAG requires a well-prepared, relevant document set for effective answers.
- Limitations include inability to invent new facts or learn automatically from new queries.

## Try It Yourself

Create three short sample documents of your own. Assign each a made-up 3-dimensional vector to represent its embedding. Then create a sample query and give it a 3D vector as well. Compare the query vector to each document vector using the cosine similarity formula and identify which document is the closest match.

## Further Resources

- 🎥 [Local Retrieval Augmented Generation (RAG) from Scratch (step by step tutorial) by Daniel Bourke](https://www.youtube.com/watch?v=qN_2fnOPY-M)
- 📄 [rag-tutorial (GitHub) — Building a complete RAG pipeline from scratch by Joe Scharf](https://github.com/joescharf/rag-tutorial)
- 📘 [RAG Foundations — Interactive AI Labs (Data AI Hub)](https://www.dataaihub.co/labs/rag)
- 📄 [How to Build a RAG System from Scratch, One Stage at a Time — TensorTonic](https://www.tensortonic.com/guides/build-a-rag-system-from-scratch)

---

**Coming up on Day 71:** LangChain Fundamentals: Chains, Prompts, and Memory