
"""RAG-based customer support policy assistant."""

import os
import pandas as pd
import chromadb


POLICY_DIR = "data/policies"


def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping chunks."""

    chunks = []
    start = 0

    while start + overlap < len(text):
        chunk = text[start:start + size].strip()

        if chunk:
            chunks.append(chunk)

        start += size - overlap

    return chunks


def load_policy_chunks():
    """Load policy files and create overlapping text chunks."""

    all_chunks = []

    for filename in sorted(os.listdir(POLICY_DIR)):
        if filename.endswith(".txt"):
            file_path = os.path.join(POLICY_DIR, filename)

            with open(file_path, "r", encoding="utf-8") as file:
                text = file.read()

            chunks = chunk_text(text)

            for index, chunk in enumerate(chunks):
                all_chunks.append({
                    "id": f"{filename}_{index}",
                    "source": filename,
                    "chunk": index,
                    "text": chunk
                })

    return all_chunks


def create_vector_database(chunks):
    """Create an in-memory ChromaDB collection."""

    client = chromadb.Client()

    embedding_function = chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )

    collection = client.create_collection(
        name="tata_play_policy_vectors",
        embedding_function=embedding_function,
        metadata={"hnsw:space": "cosine"}
    )

    collection.add(
        ids=[item["id"] for item in chunks],
        documents=[item["text"] for item in chunks],
        metadatas=[
            {
                "source": item["source"],
                "chunk": item["chunk"]
            }
            for item in chunks
        ]
    )

    print("Vector database created successfully!")
    print("Stored chunks:", collection.count())

    return collection


def retrieve(query, collection, k=3):
    """Retrieve the top relevant policy chunks."""

    results = collection.query(
        query_texts=[query],
        n_results=k
    )

    retrieved_chunks = []

    for i in range(len(results["documents"][0])):
        retrieved_chunks.append({
            "source": results["metadatas"][0][i]["source"],
            "similarity": 1 - results["distances"][0][i],
            "text": results["documents"][0][i]
        })

    return retrieved_chunks


if __name__ == "__main__":

    chunks = load_policy_chunks()
    collection = create_vector_database(chunks)

    print("\nPOLICY CHUNK SUMMARY")
    print("Total policy files:", len([
        f for f in os.listdir(POLICY_DIR)
        if f.endswith(".txt")
    ]))
    print("Total chunks:", len(chunks))

    for filename in sorted(os.listdir(POLICY_DIR)):
        if filename.endswith(".txt"):
            count = sum(
                1 for item in chunks
                if item["source"] == filename
            )
            print(filename, ":", count, "chunks")

    print("\nPOLICY RETRIEVAL TEST")

    query = "How much does an additional technician visit cost?"

    results = retrieve(query, collection, k=3)

    for item in results:
        print("\nSource:", item["source"])
        print("Similarity:", round(item["similarity"], 3))
        print("Text:", item["text"])

    print("\nRETRIEVAL EVALUATION")

    eval_df = pd.read_csv("data/policy_eval.csv")

    top1_correct = 0
    top3_correct = 0
    answerable_count = 0

    for _, row in eval_df.iterrows():
        results = retrieve(row["question"], collection, k=3)

        if row["expected_file"] != "unanswerable":
            answerable_count += 1

            sources = [item["source"] for item in results]

            if sources and sources[0] == row["expected_file"]:
                top1_correct += 1

            if row["expected_file"] in sources:
                top3_correct += 1

    print("Answerable questions:", answerable_count)
    print("Top-1 correct:", top1_correct)
    print("Top-3 correct:", top3_correct)
    print("Top-1 accuracy:", round(top1_correct / answerable_count, 3))
    print("Top-3 accuracy:", round(top3_correct / answerable_count, 3))
    print("\nRETRIEVAL EVALUATION")
    print("Answerable questions:", answerable_count)
    print("Top-1 correct:", top1_correct)
    print("Top-3 correct:", top3_correct)
    print("Top-1 accuracy:", round(top1_correct / answerable_count, 3))
    print("Top-3 accuracy:", round(top3_correct / answerable_count, 3))
    print("\nSIMILARITY SCORE ANALYSIS")
    

    answerable_scores = []
    unanswerable_scores = []

    for _, row in eval_df.iterrows():
        results = retrieve(row["question"], collection, k=3)

        if results:
            score = results[0]["similarity"]

            if row["expected_file"] == "unanswerable":
                unanswerable_scores.append(score)
            else:
                answerable_scores.append(score)

    print("Answerable similarity scores:")
    print([round(x, 3) for x in answerable_scores])

    print("\nUnanswerable similarity scores:")
    print([round(x, 3) for x in unanswerable_scores])

    print("\nAnswerable mean:",
          round(sum(answerable_scores) / len(answerable_scores), 3))

    print("Unanswerable mean:",
          round(sum(unanswerable_scores) / len(unanswerable_scores), 3))
