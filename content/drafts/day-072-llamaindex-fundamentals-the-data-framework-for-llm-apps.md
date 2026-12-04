---
day: 72
generated_at: '2026-12-04T17:30:53.141403+00:00'
phase: Phase 9 — Embeddings & Retrieval / RAG Foundations
recap_summary: Explained how LlamaIndex enables large language models to answer questions
  using custom data by ingesting, chunking, indexing, and retrieving relevant content
  from documents before generating responses.
status: pending_review
title: 'Day 72: LlamaIndex Fundamentals: The Data Framework for LLM Apps'
topic_title: 'LlamaIndex Fundamentals: The Data Framework for LLM Apps'
---

## What is LlamaIndex?

LlamaIndex is a toolkit for building data-powered applications with large language models (LLMs).

A large language model (LLM) is a type of artificial intelligence, like GPT-4, that can generate text, answer questions, and write code or summaries. On their own, LLMs only “know” what was in their original training data—and they can’t access your private documents, company reports, or internal notes.

LlamaIndex bridges this gap. It connects your own data—such as PDFs, databases, websites, or markdown files—to an LLM. This means you can ask questions about your specific data and get relevant, accurate answers, not just generic internet knowledge.

Think of LlamaIndex as a middle layer between your raw data and the LLM. It organizes your information so the model can actually use it.

---

## Why Do LLM Apps Need a Data Framework?

Suppose you want to build an assistant that answers questions about your company’s onboarding documents. If you simply copy all those documents into an LLM prompt, you’ll hit three main problems:

- **Length limits:** LLMs have strict limits on how much text they can process at once.
- **Cost and speed:** Sending large amounts of text every time gets expensive and slow.
- **Relevance:** Usually, only a small part of your data is needed to answer a question.

You might also want your assistant to reflect the latest information as new documents come in. Re-training the entire LLM every time is not practical.

What’s needed is a system that can:
1. **Ingest** your data, no matter its format.
2. **Find** the most relevant parts of that data for any given question.
3. **Provide** just those relevant snippets to the LLM to produce a precise answer.

LlamaIndex is designed for exactly this. It makes your data searchable and usable by LLMs. This keeps both costs and complexity under control.

---

## How LlamaIndex Works: From Data Ingestion to Answer Generation

A typical LlamaIndex workflow involves four main steps:

**1. Data Ingestion**  
Documents are loaded in, whether they’re PDFs, web pages, markdown files, or database tables.

**2. Chunking and Indexing**  
Each document is split into small sections called “chunks”—usually a paragraph or a few sentences each. LlamaIndex then creates metadata and vector representations (called embeddings) for each chunk. This makes searching efficient.

**3. Retrieval**  
When a user asks a question, LlamaIndex searches through the chunks to find the most relevant ones. This uses semantic matching: rather than looking for exact words, LlamaIndex relies on embeddings, so a question about “vacation policy” will also match “paid time off rules.”

**4. LLM Answer Generation**  
The selected relevant chunks, together with the user’s original question, are given to the LLM. The LLM uses this context to generate a focused, helpful answer.

The process, step by step:

*Raw Data → Chunking/Indexing → Semantic Search (Retrieval) → LLM Generates Answer*

---

## Core Concepts in LlamaIndex: Chunks, Indexes, and Retrieval

Here are the main building blocks:

### Chunk

A **chunk** is a small section of your source document. For example, you might split a PDF user manual into one chunk per paragraph.

Why split? LLMs have a maximum prompt size. By working with chunks, LlamaIndex can pull in only the most relevant parts of big documents.

### Index

An **index** is an organized structure that stores metadata about your chunks. In traditional databases, an index is a lookup table for finding rows faster. In LlamaIndex, the index helps retrieve relevant content using keyword search, semantic search, or both.

### Embedding

An **embedding** is a mathematical representation of text—essentially a big list of numbers (a vector) that captures its meaning. Texts with similar meanings have similar embeddings. During indexing, LlamaIndex uses an embedding model to turn each chunk into an embedding. When you ask a question, it gets embedded too. Finding the closest embeddings finds the most relevant chunks.

### Retrieval

**Retrieval** is the process of searching the indexed chunks for the best matches to a question. This is called semantic search: it finds text similar in meaning, not just similar in words.

Put together:
- Load your data and split it into chunks.
- Build an index with embeddings.
- When asked a question, retrieve the most relevant chunks.
- Use those chunks as context for the LLM to answer.

---

## A Minimal LlamaIndex Example: Indexing and Asking Questions with Your Data

Here’s a basic workflow: load a document, build an index, and query it.

Before you start, make sure you have:
- The `llama-index` package.
- Access to an embedding model (OpenAI is the default; others exist).
- Access to an LLM (OpenAI or another model with an API).

Install LlamaIndex with:

```bash
pip install llama-index
```

Here’s a minimal example using OpenAI (be sure to use your API key):

```python
from llama_index import VectorStoreIndex, SimpleDirectoryReader
from llama_index.llms.openai import OpenAI

# Step 1: Load your document(s)
documents = SimpleDirectoryReader("data/").load_data()

# Step 2: Create an index (builds embeddings)
index = VectorStoreIndex.from_documents(documents)

# Step 3: Set up your LLM for answering
llm = OpenAI(api_key="YOUR_OPENAI_API_KEY")

# Step 4: Query your data
query_engine = index.as_query_engine(llm=llm)
response = query_engine.query("What is our refund policy?")

print(response)
```

- Put a small `.txt` document (for example, `company_policy.txt`) inside a `data/` folder.
- LlamaIndex will automatically read, chunk, and index this document.
- Your LLM-powered assistant will now answer questions using only the relevant parts of your file.

Everyone’s data is different, but this general workflow stays the same: load, index, retrieve, answer.

---

## When Should You Use LlamaIndex?

LlamaIndex is most useful when you want to build applications that:
- Answer questions or chat with your own files—not just information found online.
- Add “chat with your docs” features to internal tools, support sites, or user dashboards.
- Build knowledge assistants that use internal or fast-changing data.
- Provide search, summarization, or automation when documents are too large or too many to fit in a single LLM prompt.
- Integrate both unstructured data (text, PDFs, HTML) and structured data (tables, databases) without a lot of pre-processing.

If you run into the problem, “the LLM doesn’t know X because it lives in my data,” LlamaIndex turns your static files into a searchable, interactive knowledge base. This connects your unique information to an LLM, making it answerable in your code.

---

## Key Takeaways

- LlamaIndex connects private or custom data sources to large language models for specialized question answering.
- The workflow includes data ingestion, chunking, indexing with embeddings, retrieval, and LLM-powered answer generation.
- Chunks are small document sections stored with metadata for efficient semantic search.
- Using LlamaIndex keeps LLM applications efficient by reducing prompt length, cost, and irrelevant context.
- It supports unstructured and structured data, enabling knowledge assistants for proprietary information.

## Try It Yourself

Install the LlamaIndex package and use it to index a small text document you own (such as a README or policy file). Write and run a script that loads the document, creates an index, and queries it with a question answerable only from your text. Experiment by changing the chunk size parameter and observe if the quality or detail of the generated answers changes.

## Further Resources

- 🎥 [A deep dive into Retrieval‑Augmented Generation with LlamaIndex](https://www.youtube.com/watch?v=Y0FL7BcSigI)
- 🎥 [Introduction to LlamaIndex with Python](https://www.youtube.com/watch?v=cCyYGYyCka4)
- 📘 [Embeddings | Developer Documentation (LlamaIndex)](https://developers.llamaindex.ai/python/framework/module_guides/models/embeddings/?trk=article-ssr-frontend-pulse_little-text-block)
- 📘 [LlamaIndex Framework, by the makers of LlamaParse](https://developers.llamaindex.ai/python/framework/?trk=public_post_comment-text)
- 📄 [Building a Production‑Ready RAG Pipeline with LlamaIndex](https://blog.redlinesoft.net/posts/building-production-ready-rag-pipeline-llamaindex/)

---

**Coming up on Day 73:** Advanced RAG: Re-Ranking and Hybrid Search