---
day: 71
generated_at: '2026-12-03T10:46:57.754968+00:00'
phase: Phase 9 — Embeddings & Retrieval / RAG Foundations
recap_summary: Explained how LangChain enables engineers to build robust applications
  by organizing LLM interactions through chains, reusable prompt templates, and conversation
  memory modules.
status: pending_review
title: 'Day 71: LangChain Fundamentals: Chains, Prompts, and Memory'
topic_title: 'LangChain Fundamentals: Chains, Prompts, and Memory'
---

# What is LangChain? Why Engineers Use It

LangChain is a Python library that helps you organize and control how you use large language models (LLMs) in real applications. Most LLMs, like GPT-3 or GPT-4, let you send in some text (a "prompt") and get back a response. This works for simple, one-off questions. But if you’re building real systems—like chatbots, digital assistants, or tools that connect to databases—you quickly need more: carrying context, handling user inputs, and interacting with outside data or APIs.

LangChain solves these problems by letting you build pipelines called **chains**. A chain is a way to string together LLM calls, prompt logic, memory, and data retrieval into one process. If using a single LLM prompt is like typing a command into a shell, then a chain is like a script—connecting many steps to solve harder problems.

For engineers, this means you don’t need to invent your own tools for reusing prompts, passing context, or calling APIs from scratch. LangChain gives you reusable building blocks for these jobs.

---

## Chains: Connecting Language Tasks Step by Step

A **chain** in LangChain is a sequence of steps. Each step can be an LLM call, a text processor, a data fetch from the web, or something else. Each step takes some input, does its job, and hands its output to the next step.

Picture an assembly line in a factory. Each station adds something new. In LangChain, the output of one step becomes the input to the next. With chains, you can automate flows like: summarize a web page, then answer a question about it, then fetch more details if needed—all in one smooth workflow.

Chains can mix and match different block types: prompt generators, memory managers (for remembering earlier context), and LLMs themselves. This composability is why so many modern AI systems are using LangChain.

---

## Prompts in LangChain: Templates Instead of Hardcoded Strings

To talk to an LLM, you send in a prompt. In the simplest projects, prompts are just strings in code, like:

```python
prompt = "Write a short poem about a dog."
```

That’s fine for one use. But what if you want to easily reuse and alter the prompt, for instance to write about a cat or a bird? Doing that with string concatenation quickly gets messy.

LangChain offers **PromptTemplate** objects. These are reusable prompt patterns with fill-in-the-blank placeholders. This makes your code more flexible and easier to update.

For example:

```python
from langchain.prompts import PromptTemplate

prompt = PromptTemplate(
    input_variables=["animal"],
    template="Write a short poem about a {animal}."
)
```

Now you can call this prompt with any animal name, and LangChain will fill in the slot. Prompt templates take away most of the pain of managing strings by hand and make user inputs and testing much simpler.

---

## Chains in Action: Minimal Code Example

Here's a simple example. Suppose you want to use an LLM to greet someone by name, and you want to plug in any name easily.

```python
from langchain.prompts import PromptTemplate
from langchain.llms import OpenAI
from langchain.chains import LLMChain

# Define a prompt template with a placeholder for "name"
prompt = PromptTemplate(
    input_variables=["name"],
    template="Say hello to {name}."
)

# Set up the LLM (assumes an OpenAI API key is configured)
llm = OpenAI(model="gpt-3.5-turbo", temperature=0)

# Combine prompt and LLM into a chain
chain = LLMChain(llm=llm, prompt=prompt)

# Run the chain with a specific input
output = chain.run({"name": "Sam"})
print(output)
```

What’s happening here:
- The chain takes your input (`{"name": "Sam"}`).
- It fills in the prompt, making "Say hello to Sam."
- It sends that prompt to the LLM.
- The response from the LLM is printed.

---

## Memory: Giving LLMs Context From Earlier Steps

By default, LLMs don’t "remember" anything between calls. Each time you ask a question, the model only sees your new prompt. If you want the LLM to act as if it remembers a running conversation, you have to include all previous exchanges in your latest prompt—a clumsy process.

LangChain adds **memory** modules for this. Memory modules are like notepads: they keep track of previous exchanges and supply that context when needed. They don’t actually give the LLM a brain, but they make every prompt include the right context at the right time. This creates the illusion of an ongoing, interactive conversation.

---

## Memory in Practice: Retaining Chat History

Let’s update the earlier example to make a conversational chatbot that remembers what’s said. We’ll use `ConversationBufferMemory`, the simplest memory module, which keeps a transcript of previous turns.

```python
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationChain

# Create a memory buffer to keep conversation history
memory = ConversationBufferMemory()

# Build a conversational chain that uses memory
conversation = ConversationChain(
    llm=llm,
    memory=memory
)

# First input
print(conversation.run("Hi, I'm Sam!"))
# Second input, referring back to earlier
print(conversation.run("What did I just tell you about my name?"))
```

What this does:
- On the first call, you introduce yourself ("Hi, I'm Sam!"). The LLM answers.
- The memory buffer logs this exchange.
- On the second call, your prompt ("What did I just tell you about my name?") references earlier context.
- LangChain automatically supplies the history, so the LLM can answer based on what you already said.

Without memory, your second input would arrive as a standalone prompt. The LLM would not know your name was "Sam." With memory, it behaves much more like a real conversation.

LangChain has several memory strategies, from simple buffers to more complex options like limiting memory to the latest tokens, or tracking named entities. `ConversationBufferMemory` is the place to start: it works like a running transcript.

---

## Summary

LangChain provides three main tools that make working with LLMs in real-world pipelines much easier:

- **Chains** let you link together LLM calls, prompt logic, and data steps into repeatable workflows.
- **Prompt templates** turn rigid hard-coded text into flexible, reusable instructions.
- **Memory** lets your apps keep context from earlier steps, so LLMs "remember" conversational history or process state.

You’ve now seen the difference in code, from simple “ask the LLM” calls to flexible chains and to conversational systems that act as if they remember their users. With these building blocks, tasks that once required lots of one-off code become simple, composable, and testable.

---

## Key Takeaways

- LangChain chains connect multiple processing steps for complex LLM workflows.
- PromptTemplate objects allow flexible, reusable prompts with variable placeholders.
- Memory modules supply past context so LLMs can maintain conversational history.
- Combining chains, prompts, and memory simplifies engineering real-world AI systems.

## Try It Yourself

Modify the provided LangChain chain example to accept a user's name as input, greet them, and then follow up with a second prompt that references the user's name within the same conversation. Use a prompt template for greeting and ConversationBufferMemory to remember prior exchanges, confirming that the system recalls the name in the follow-up.

## Further Resources

- 🎥 [LangChain Tutorial for Beginners: Vector Database and RAG Ingestion](https://www.youtube.com/watch?v=qXOchjCKt0A)
- 🎥 [Complete RAG Tutorial | Indexes, Embeddings, Vectors & Retrieval Step by Step | Langchain @SCALER](https://www.youtube.com/watch?v=BnpW1pDWr64)
- 📄 [LangChain Tutorial: From Prompts to RAG and AI Agents – Real Python](https://realpython.com/langchain-tutorial/)
- 📄 [GitHub – langchain‑rag‑tutorial (hands‑on notebooks for RAG fundamentals)](https://github.com/gianlucamazza/langchain-rag-tutorial)
- 📘 [Build a custom RAG agent with LangGraph – official LangChain tutorial](https://langchain-ai.github.io/langgraph/tutorials/customer-support/customer-support/)

---

**Coming up on Day 72:** LlamaIndex Fundamentals: The Data Framework for LLM Apps