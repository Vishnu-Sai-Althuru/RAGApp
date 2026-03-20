# main.py

from rag import load_docs, chunk_docs, create_vectorstore, rag_pipeline
from evaluation import evaluate_one
from cost_report import generate_report
from evaluation import evaluate_one, evaluate_batch, summarize_results, dataset

# Load + index
docs = load_docs("data/AI-NOTES-UNIT-1.pdf")
chunks = chunk_docs(docs)
vectordb = create_vectorstore(chunks)

# Query
query = "What is AI ?"
# First call
result1 = rag_pipeline(query, vectordb)

# Second call (same query → should hit cache)
result2 = rag_pipeline(query, vectordb)

print("ANSWER:", result2["answer"])
print("SOURCES:", result2["sources"])

# Evaluate
eval_result = evaluate_one({
    "question": query,
    "answer": result2["answer"],
    "context": result2["context"]
})

print("EVALUATION:", eval_result)

# Cost
print("COST:", generate_report())

# Batch evaluation
results = evaluate_batch(dataset)
print("BATCH RESULTS:", results)

summary = summarize_results(results)
print("SUMMARY:", summary)