---
day: 74
generated_at: '2026-12-08T20:59:26.729057+00:00'
phase: Phase 9 — Embeddings & Retrieval / RAG Foundations
recap_summary: Explained how Retrieval-Augmented Generation (RAG) systems work, why
  evaluation is necessary, key evaluation metrics like precision, recall, F1, ROUGE,
  and BLEU, and outlined both human and automated approaches to evaluating RAG systems.
status: pending_review
title: 'Day 74: Evaluating RAG Systems'
topic_title: Evaluating RAG Systems
---

Retrieval-Augmented Generation (RAG) systems combine two main steps: retrieval and generation.

**Retrieval** is searching a large set of documents to find passages likely to contain an answer to a user's question.  
**Generation** is using a language model (like GPT or similar) to write a natural-language answer, given the context found during retrieval.

Language models by themselves often make factual mistakes—sometimes called “hallucinations”—because they predict the next words based on patterns in their training data, not by verifying facts. By combining these models with retrieval from trusted sources, RAG systems produce answers that are more accurate and stay up-to-date as new documents are added.

Real-world RAG systems are common in customer support, search assistants, enterprise Q&A, and any domain where answers must be grounded in real documents rather than just sounding correct.

---

## Why RAG Systems Need Evaluation

A strong language model and a big document database do not guarantee good answers.

RAG systems fail in subtle ways:
- The retrieval step can miss relevant documents or return off-topic ones.
- The generation step can ignore facts, misread the retrieved context, or even invent ("hallucinate") details.

The stakes are high. A healthcare assistant can give unsafe advice. A legal Q&A tool can miss crucial precedents. Technical support tools can confuse users.

Systematic evaluation is how you find out if your RAG system is reliable.

---

## What Makes a Good RAG System?

A good RAG system has several important qualities:
- **Accuracy**: Does the system provide the right answer? If asked, “Who won the 2020 Nobel Prize in Literature?” it should respond with the correct name.
- **Relevance**: Are the retrieved documents really about the question? If the user asks about "Python error handling" and gets unrelated docs, that’s a failure of relevance.
- **Factuality**: Is the generated answer factually correct? The right document can still result in a wrong answer if the generation step gets details wrong.
- **Completeness**: Does the answer include all necessary details, or does it leave out important information?
- **Latency**: Is the answer returned quickly enough to be useful?

---

## Human and Automated Evaluation

There are two main ways to assess RAG quality:

**Human evaluation:**  
Humans look at each answer and judge if it’s helpful, correct, or relevant.  
Humans understand nuance, so this is often the most accurate way.  
But it’s slow, expensive, and difficult to scale.

**Automated evaluation:**  
Algorithms or metrics score your system.  
This might mean comparing retrieved documents to a gold-standard list, or using natural-language similarity scores for generated answers.  
Automated metrics are fast and consistent, but can miss subtleties or penalize harmless changes in wording.

---

## Core Metrics for RAG Evaluation

Here are key metrics for RAG, with concrete explanations:

- **Precision (retrieval):**  
  The fraction of retrieved documents that are actually relevant.  
  Example: If you return 5 documents and 3 are helpful, precision is 0.6.

- **Recall (retrieval):**  
  The fraction of all relevant documents that were actually retrieved.  
  Example: If there are 4 relevant docs in the database and you retrieve 3, recall is 0.75.

- **F1 Score (retrieval):**  
  The harmonic mean of precision and recall.  
  This balances both metrics in a single number.

- **ROUGE / BLEU (generation):**  
  These compare generated text to reference (“gold”) answers.  
  ROUGE measures overlap of words or phrases.  
  BLEU checks how many matching short sequences (n-grams) appear.  
  They are most useful when there’s little ambiguity in how the answer should be phrased; they can be misleading when there are many valid ways to write a correct answer.

---

## The RAG Evaluation Workflow

A minimal, end-to-end RAG evaluation looks like this:

1. **Pick test questions.**  
   Each question should have a known answer or a reference document.

2. **Run retrieval.**  
   For each question, fetch documents from your knowledge base.

3. **Check retrieval output.**  
   Did the returned documents include the right one(s)?

4. **(Optionally) Generate answers.**  
   Use the retrieved documents to generate an answer with your language model.

5. **Score outputs.**  
   For retrieval, check if the relevant document is present (and where in the ranking).  
   For generation, compare to the reference answer using metrics (like ROUGE/BLEU) or human ratings.

6. **Log the results.**  
   Record successes and failures so you can target improvements.

---

## Concrete Example: RAG Evaluation in Code

Let’s make this approach tangible. Imagine you have:
- A list of questions and their correct answers.
- A small set of documents.
- A retrieval function that returns the document with the most words in common with the question.
- Code to count how often the right document is retrieved.

Here’s an example in Python:

```python
questions = [
    {"question": "Who wrote Hamlet?", "answer": "Shakespeare"},
    {"question": "Largest planet in our solar system?", "answer": "Jupiter"},
    {"question": "Capital of France?", "answer": "Paris"},
]

documents = [
    "Jupiter is the largest planet in the solar system.",
    "Paris is the capital of France.",
    "Hamlet is a play written by William Shakespeare.",
]

# Simple retrieval: score by word overlap between question and document
def retrieve(question, corpus):
    q_words = set(question.lower().split())
    best_doc = None
    best_score = 0
    for doc in corpus:
        doc_words = set(doc.lower().split())
        score = len(q_words & doc_words)
        if score > best_score:
            best_score = score
            best_doc = doc
    return best_doc

correct = 0

for qa in questions:
    retrieved = retrieve(qa["question"], documents)
    if qa["answer"].lower() in retrieved.lower():
        correct += 1

accuracy = correct / len(questions)
print(f"Simple retrieval accuracy: {accuracy:.2f}")
```

Each question is retrieved, and you check if the expected answer is in the retrieved document.

This basic loop demonstrates the evaluation backbone:  
- Define what counts as a “correct” retrieval  
- Attempt retrieval  
- Count successes to compute accuracy

In production, you’ll use smarter retrieval systems and may score generated answers with automatic or human evaluation. But this minimal setup shows the principle.

---

## Key Takeaways

- RAG systems combine document retrieval with language generation for grounded, accurate answers.
- Evaluation is essential to ensure RAG system reliability and correctness.
- Important metrics include precision, recall, F1 score for retrieval, and ROUGE/BLEU for generation.
- Human evaluation captures nuance but is expensive; automated metrics are faster but may miss details.
- A basic RAG evaluation workflow involves creating test questions, running retrieval, scoring results, and logging outcomes.

## Try It Yourself

Write three sample questions and answers of your own, then prepare five documents (one relevant for each question, two irrelevant). Implement a simple function that uses keyword overlap to match each question to the most relevant document. Test your function and record how many times it selects the intended document.

## Further Resources

- 🎥 [6.1 How to evaluate a RAG system: methods and metrics](https://www.youtube.com/watch?v=qI2qQfOG0Js)
- 🎥 [RAG Evaluation Metrics Tutorial](https://www.youtube.com/watch?v=f8zMrSysnjY)
- 📄 [Evaluating Retrieval Augmented Generation: A Comprehensive Review of Evaluation Dimensions, Question Types, and Application](https://link.springer.com/article/10.1007/s42979-026-05134-x)

---

**Coming up on Day 75:** When to Fine-Tune vs. Prompt Engineer vs. RAG