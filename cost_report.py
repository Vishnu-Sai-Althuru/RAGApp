# cost_report.py

# -----------------------------
# 1. CACHES
# -----------------------------
llm_cache = {}
retrieval_cache = {}

stats = {
    "prompt_tokens": 0,
    "response_tokens": 0,
    "total_tokens": 0,
    "llm_calls": 0,
    "llm_cache_hits": 0,
    "retrieval_cache_hits": 0,
    "batch_calls": 0
}


# -----------------------------
# 2. TOKEN COUNT (Better Approx)
# -----------------------------
def count_tokens(text):
    return max(1, int(len(text) / 4))  # rough approximation


# -----------------------------
# 3. CACHED LLM CALL
# -----------------------------
def cached_llm_call(prompt, llm_func):
    if prompt in llm_cache:
        stats["llm_cache_hits"] += 1
        return llm_cache[prompt]

    response = llm_func(prompt)

    # token tracking
    prompt_tokens = count_tokens(prompt)
    response_tokens = count_tokens(response)

    stats["prompt_tokens"] += prompt_tokens
    stats["response_tokens"] += response_tokens
    stats["total_tokens"] += prompt_tokens + response_tokens
    stats["llm_calls"] += 1

    llm_cache[prompt] = response

    return response


# -----------------------------
# 4. CACHED RETRIEVAL
# -----------------------------
def cached_retrieve(query, retrieve_func):
    if query in retrieval_cache:
        stats["retrieval_cache_hits"] += 1
        return retrieval_cache[query]

    docs = retrieve_func(query)
    retrieval_cache[query] = docs

    return docs


# -----------------------------
# 5. BATCH LLM CALL (🔥 NEW)
# -----------------------------
def batch_llm_calls(prompts, llm_func):
    results = []

    stats["batch_calls"] += 1

    for prompt in prompts:
        results.append(cached_llm_call(prompt, llm_func))

    return results


# -----------------------------
# 6. COST REPORT
# -----------------------------
def generate_report():
    cost_per_token = 0.000002  # simulated

    total_cost = stats["total_tokens"] * cost_per_token

    return {
        "prompt_tokens": stats["prompt_tokens"],
        "response_tokens": stats["response_tokens"],
        "total_tokens": stats["total_tokens"],
        "llm_calls": stats["llm_calls"],
        "llm_cache_hits": stats["llm_cache_hits"],
        "retrieval_cache_hits": stats["retrieval_cache_hits"],
        "batch_calls": stats["batch_calls"],
        "estimated_cost": round(total_cost, 6)
    }


# -----------------------------
# 7. RESET (🔥 USEFUL)
# -----------------------------
def reset_stats():
    for key in stats:
        stats[key] = 0

    llm_cache.clear()
    retrieval_cache.clear()