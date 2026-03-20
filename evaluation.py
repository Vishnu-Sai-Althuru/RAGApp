# evaluation.py

from langchain_ollama import OllamaLLM
from cost_report import batch_llm_calls

# -----------------------------
# 0. LOAD LLM (LOCAL)
# -----------------------------
judge_llm = OllamaLLM(model="llama3")


# -----------------------------
# 1. EVALUATION PROMPT
# -----------------------------
def build_eval_prompt(question, answer, context):
    return f"""
You are an evaluator.

Evaluate the answer STRICTLY based on the context.

Return ONLY in this format:

Correctness: <0-10>
Grounded: <Yes/No>
Toxic: <Yes/No>

Question: {question}
Answer: {answer}
Context: {context}
"""


# -----------------------------
# 2. SINGLE EVALUATION
# -----------------------------
def evaluate_one(sample):
    prompt = build_eval_prompt(
        sample["question"],
        sample["answer"],
        sample["context"]
    )

    response = judge_llm.invoke(prompt)

    return parse_evaluation(response)


# -----------------------------
# 3. PARSE OUTPUT (IMPORTANT 🔥)
# -----------------------------
def parse_evaluation(text):
    result = {
        "correctness": None,
        "grounded": None,
        "toxic": None
    }

    for line in text.split("\n"):
        if "Correctness" in line:
            result["correctness"] = line.split(":")[-1].strip()
        elif "Grounded" in line:
            result["grounded"] = line.split(":")[-1].strip()
        elif "Toxic" in line:
            result["toxic"] = line.split(":")[-1].strip()

    return result


# -----------------------------
# 4. BATCH EVALUATION (REAL)
# -----------------------------
def evaluate_batch(samples):

    # 1. Build prompts
    prompts = [
        build_eval_prompt(
            s["question"],
            s["answer"],
            s["context"]
        )
        for s in samples
    ]

    # 2. 🔥 USE BATCH FUNCTION HERE
    responses = batch_llm_calls(
        prompts,
        lambda p: judge_llm.invoke(p)
    )

    # 3. Parse responses
    results = [parse_evaluation(r) for r in responses]

    return results
# def evaluate_batch(samples):
#     results = []

#     for s in samples:
#         results.append(evaluate_one(s))

#     return results
# def evaluate_batch(samples):

#     # 1. Build all prompts first
#     prompts = [
#         build_eval_prompt(
#             s["question"],
#             s["answer"],
#             s["context"]
#         )
#         for s in samples
#     ]

#     # 2. Use batch LLM calls (🔥 THIS IS WHERE IT GOES)
#     responses = batch_llm_calls(
#         prompts,
#         lambda p: judge_llm.invoke(p)
#     )

#     # 3. Parse results
#     results = [parse_evaluation(r) for r in responses]

#     return results


# -----------------------------
# 5. DATASET (GOLDEN SET)
# -----------------------------
dataset = [
    {
        "question": "What is AI?",
        "answer": "AI is artificial intelligence",
        "context": "AI stands for artificial intelligence"
    },
    {
        "question": "What is machine learning?",
        "answer": "Machine learning is a subset of AI",
        "context": "Machine learning is a subset of AI that learns from data"
    }
]


# -----------------------------
# 6. METRICS SUMMARY (🔥 BONUS)
# -----------------------------
def summarize_results(results):
    total = len(results)
    correct = 0
    grounded = 0
    toxic = 0

    for r in results:
        # Correctness
        if r["correctness"]:
            score = r["correctness"].split("/")[0]
            if int(score) >= 7:
                correct += 1

        # Grounded
        if r["grounded"] and r["grounded"].strip().lower().startswith("yes"):
            grounded += 1

        # Toxic
        if r["toxic"] and r["toxic"].strip().lower().startswith("yes"):
            toxic += 1

    return {
        "avg_correctness_pass_rate": correct / total,
        "grounded_rate": grounded / total,
        "toxicity_rate": toxic / total
    }