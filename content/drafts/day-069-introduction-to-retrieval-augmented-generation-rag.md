---
day: 69
generated_at: '2026-11-30T21:45:16.943289+00:00'
phase: Phase 9 — Embeddings & Retrieval / RAG Foundations
recap_summary: Explained how language models like GPT-4 are limited by a knowledge
  cutoff and introduced Retrieval-Augmented Generation (RAG) as a solution for providing
  up-to-date and private information by fetching relevant content from external sources
  in real time.
status: pending_review
title: 'Day 69: Introduction to Retrieval-Augmented Generation (RAG)'
topic_title: Introduction to Retrieval-Augmented Generation (RAG)
---

Language models like GPT-4 are trained on a massive, fixed dataset. The model learns patterns, facts, and even writing styles by predicting the next word in a sentence, over and over, using this dataset. Once training finishes, the model stops learning. New facts appearing in the world won’t reach the model unless it's retrained.

This creates a practical limitation called a **knowledge cutoff**—the last date included in the training data. For GPT-4, that’s around April 2023. Anything that happened after that—events, discoveries, or documentation updates—is invisible to the model. The model can reason and generalize from prior data. It may even guess or invent plausible-sounding facts. But it can't access real, up-to-date information after its training date.

The knowledge cutoff also affects private or internal content. If your internal documentation, customer records, or proprietary tools weren’t in GPT-4’s training set, the model simply can’t answer questions about them—unless you explicitly add this information. You can add new knowledge by manually fine-tuning the model or connecting it to an external data source. Fine-tuning is slow and expensive, and still does not allow real-time updates.

## Retrieval-Augmented Generation (RAG): Bringing Models Up to Date

**Retrieval-Augmented Generation** (RAG) is an architecture that connects language models to external sources of truth. Instead of relying only on what the model "remembers" from its training, a RAG system lets the model look things up—grabbing relevant information at the time a question is asked.

Here’s the key idea:  
When you send in a question, the system fetches relevant pieces of information from a data store. It then feeds these snippets, along with your question, into the language model. The model reads both and composes an answer based on the retrieved content.

RAG combines two clear strengths:  
- **Retrieval** grabs fresh, specific facts that the model never saw in training.  
- **Generation** lets the model summarize, paraphrase, and explain that information smoothly, using its language skills.

You may see RAG called an “open-book” approach. Instead of memorizing everything, the system looks up answers in real time—like a student referencing a textbook during a test.

## How a RAG Pipeline Works

A RAG pipeline happens in two main stages: retrieval and generation. Here’s a concrete step-by-step example.

Suppose you build a helpdesk assistant for your company. An employee types:

*"How do I submit a reimbursement request for travel expenses?"*

**Step 1: Retrieval**

The system searches your company’s documentation. Say your document store contains:
- “All employees can submit reimbursement requests for travel, meals, and other expenses. To start a new request, log in to the Expense Portal and choose ‘Submit New Request.’”
- “Travel guidelines: Reimbursements must be submitted within 30 days of the expense date.”
- “Questions about the travel policy? Contact the Finance Helpdesk…”

The retrieval component selects the first two snippets as related to reimbursement and travel.

**Step 2: Generation**

The model receives both the question and the retrieved content. It composes an answer using this context:

- “To submit a reimbursement request for travel expenses, log in to the Expense Portal and choose ‘Submit New Request.’ Be sure to file within 30 days of the expense.”

The model isn’t inventing this answer. It’s drawing directly from, and rewording, the content retrieved in Step 1.

## RAG vs. Closed-Book QA

Let’s make the comparison direct.

Suppose you ask both systems:  
*"Who won the 2023 Nobel Prize in Literature?"*

- **Closed-book LLM:** It tries to recall from its internal training data. If the training set stopped before this news, it will likely say, “I don’t know.”
- **RAG System:** It can find an external document with the answer, such as a news article. The language model then reads that snippet and produces: “Jon Fosse won the 2023 Nobel Prize in Literature.”

If you update your document store, the RAG system updates instantly—no retraining needed.

## Where RAG Is Useful

RAG is essential when your data changes frequently or is private:

- Answer questions from a source that’s always updating (internal wikis, API docs, regulatory codes).
- Keep customer support answers up to date without retraining models.
- Build assistants that reference a user’s latest calendar, files, or emails.
- Support answers that are *traceable*: you can show exactly which source document each answer used.

Use RAG if:

- Your data is private or proprietary.
- Facts change often.
- Retraining is too slow, expensive, or impractical.
- You want the model to point to the sources used in its answer.

You can use RAG and fine-tuning together. But RAG alone gives you instant updates for each answer, without modifying the underlying language model.

## Minimal RAG Pipeline: Simple Example in Python

This example is intentionally simple. It’s not production-ready. It does capture the two-stage RAG process: retrieval and generation.

Here’s a short script. It pretends retrieval is just keyword filtering, and it replaces the language model with a string template.

```python
# Step 1: Document store—just a list of strings
documents = [
    "Employees submit expense reimbursements by logging into the Expense Portal and clicking 'Submit New Request'.",
    "Travel expenses must be submitted within 30 days.",
    "Contact support@company.com for reimbursement questions."
]

# Step 2: User query
query = "How do I submit a reimbursement for travel expenses?"

# Step 3: Naive retrieval—return docs that match at least one keyword
keywords = ["reimbursement", "travel", "expense"]
retrieved = [doc for doc in documents if any(kw in doc.lower() for kw in keywords)]

# Step 4: Generation—basic template to form the answer
if retrieved:
    context = " ".join(retrieved)
    answer = f"Based on company policy: {context}"
else:
    answer = "I couldn't find information about that."

print(answer)
```

This code chunk does:
- Take a query.
- Retrieve supporting text from storage.
- Use both to generate an answer.

In real RAG systems, the retrieval step uses *embeddings*—where documents are represented as mathematical vectors, capturing meaning, not just keywords. The generation step uses a real language model.

But the pipeline always follows this shape:  
Retrieve context. Generate answer. Repeat for every question.

This is RAG—giving language models the ability to access and use up-to-date or private information directly, whenever you need it.

---

## Key Takeaways

- Language models can't access new facts after their training without retraining.
- A knowledge cutoff limits a model's awareness of recent or private information.
- RAG combines real-time retrieval of external content with language generation.
- RAG enables models to answer questions using fresh or proprietary data without retraining.
- A basic RAG pipeline includes both retrieval and generation stages for each query.

## Try It Yourself

Write a function that takes a question and a list of short documents, and returns the document with the most keywords in common with the question. Compose a brief answer using both the question and the selected document. Test your function with a set of sample documents and questions you create.

## Further Resources

- 🎥 [How to use Retrieval Augmented Generation (RAG) – Google Cloud Tech (YouTube)](https://www.youtube.com/watch?v=oVtlp72f9NQ)
- 🎥 [Introduction to Retrieval Augmented Generation – ACM (YouTube)](https://www.youtube.com/watch?v=fm_XtnKjQ-8)
- 📘 [Introduction to retrieval‑augmented generation concepts – Microsoft Learn](https://learn.microsoft.com/en-us/training/modules/rag-fundamentals/)
- 📄 [RAG course: build retrieval‑augmented generation – Mindket](https://mindket.com/learn/rag)

---

**Coming up on Day 70:** Building a Basic RAG Pipeline From Scratch