
"""Evaluate grounded and ungrounded RAG policy answers."""

import re
import pandas as pd
import mock_llm

from rag_policy import (
    load_policy_chunks,
    create_vector_database,
    retrieve
)
from llm_client import call_llm

THRESHOLD = 0.32
FALLBACK = "I don't have enough information to answer that."


def answer_grounded(question, results):
    """Generate an answer using retrieved policy context."""

    if not results:
        return FALLBACK

    context = "\n\n".join(
        f"[{item['source']}]\n{item['text']}"
        for item in results
    )

    stopwords = {
        "what", "when", "where", "who", "how", "why",
        "is", "are", "was", "were", "the", "a", "an",
        "to", "of", "in", "on", "for", "and", "or",
        "does", "do", "can", "i", "my", "it", "if",
        "within", "after", "before", "than", "with",
        "from", "by", "be", "this", "that", "as",
        "happens", "provide", "get", "made", "much",
        "many", "subscriber", "service"
    }

    question_words = set(re.findall(r"[a-z0-9]+", question.lower()))
    context_words = set(re.findall(r"[a-z0-9]+", context.lower()))

    meaningful_words = question_words - stopwords
    overlap = meaningful_words.intersection(context_words)

    similarity = results[0]["similarity"]

    if similarity < THRESHOLD and len(overlap) < 2:
        return FALLBACK

    system_message = (
    "POLICY ASSISTANT. Answer using only the supplied context. "
    "Match the meaning of the question with relevant policy sentences, "
    "even when different words are used. "
    "Do not invent facts. If the context does not contain the answer, "
    "reply exactly: " + FALLBACK
)

    user_message = (
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION:\n{question}"
    )

    return call_llm([
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message}
    ])


def answer_ungrounded(question):
    """Generate an answer without policy context."""

    return call_llm([
        {
            "role": "system",
            "content": "POLICY ASSISTANT. Answer the question."
        },
        {"role": "user", "content": question}
    ])


def main():
    """Evaluate grounded and ungrounded answers."""

    chunks = load_policy_chunks()
    collection = create_vector_database(chunks)

    eval_df = pd.read_csv("data/policy_eval.csv")
    mock_llm.reset()

    results_list = []

    for _, row in eval_df.iterrows():
        question = row["question"]
        expected_file = row["expected_file"]

        retrieved = retrieve(question, collection, k=3)

        top1_source = retrieved[0]["source"] if retrieved else ""
        top1_similarity = (
            retrieved[0]["similarity"] if retrieved else 0
        )

        hit_at_3 = (
            expected_file in [item["source"] for item in retrieved]
            if expected_file != "unanswerable"
            else False
        )

        grounded = answer_grounded(question, retrieved)
        ungrounded = answer_ungrounded(question)

        results_list.append({
            "question": question,
            "expected_file": expected_file,
            "top1_source": top1_source,
            "top1_similarity": round(top1_similarity, 3),
            "hit_at_3": hit_at_3,
            "grounded_answer": grounded,
            "ungrounded_answer": ungrounded
        })

    output = pd.DataFrame(results_list)
    output.to_csv("outputs/rag_eval.csv", index=False)

    print("\nGROUNDED VS UNGROUNDED EVALUATION")
    print("Total questions:", len(output))

    print(
        "Grounded fallback count:",
        (output["grounded_answer"] == FALLBACK).sum()
    )

    print("\nGROUNDED ANSWERS")
    print(output[["question", "grounded_answer"]].to_string(index=False))

    print("\nSaved: outputs/rag_eval.csv")


if __name__ == "__main__":
    main()
