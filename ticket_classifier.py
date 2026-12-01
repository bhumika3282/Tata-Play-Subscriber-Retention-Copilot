
"""Classify support tickets using weak, zero-shot and few-shot prompts."""

import os
import pandas as pd
import mock_llm

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from llm_client import call_llm


VALID_LABELS = ["billing", "signal", "plan_change", "cancellation"]


def llm_function(prompt_value):
    """Convert LangChain messages and send them to the LLM client."""
    messages = []

    for message in prompt_value.to_messages():
        role_map = {
            "system": "system",
            "human": "user",
            "ai": "assistant"
        }

        messages.append({
            "role": role_map[message.type],
            "content": message.content
        })

    return call_llm(messages)



def build_few_shot_prompt(examples):
    """Build a few-shot classifier prompt using the supplied examples."""
    example_text = "\n".join(
        f"Ticket: {row.text}\nLabel: {row.label}"
        for row in examples.itertuples()
    )

    system_prompt = f"""TICKET CLASSIFIER
You are a professional customer support ticket classifier.
Classify each ticket into exactly one of these four allowed labels:
billing, signal, plan_change, cancellation.
Respond with only the label.
Do not create any new labels.

Here are examples:
{example_text}
"""
    return ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{ticket}")
    ])

def main():
    """Run weak, zero-shot and few-shot ticket classification."""

    tickets = pd.read_csv("data/raw/tickets.csv")
    examples = pd.read_csv("data/raw/few_shot_examples.csv")

    # Remove four unreadable tickets
    tickets = tickets[
        ~tickets["text"].astype(str).str.contains(r"\.\.\.", regex=True)
    ].copy()

    print("Readable tickets:", len(tickets))

    weak_prompt = ChatPromptTemplate.from_messages([
        ("system", "Classify the ticket."),
        ("human", "{ticket}")
    ])

    strong_prompt = ChatPromptTemplate.from_messages([
        ("system", """TICKET CLASSIFIER
You are a professional customer support ticket classifier.
Classify each ticket into exactly one of these four allowed labels:
billing, signal, plan_change, cancellation.
Respond with only the label.
Do not create any new labels."""),
        ("human", "{ticket}")
    ])

    few_shot_prompt = build_few_shot_prompt(examples)

    prompts = {
        "weak": weak_prompt,
        "zero_shot": strong_prompt,
        "few_shot": few_shot_prompt
    }

    results = tickets[["ticket_id", "text", "true_category"]].copy()

    for column in prompts:
        results[column] = ""

    for prompt_name, prompt in prompts.items():

        print(f"\nRunning {prompt_name} classification...")

        mock_llm.reset()

        chain = prompt | llm_function | StrOutputParser()

        predictions = []

        for ticket in tickets["text"]:
            prediction = chain.invoke({"ticket": ticket})
            predictions.append(prediction.strip())

        results[prompt_name] = predictions

        valid_count = results[prompt_name].isin(VALID_LABELS).sum()
        correct_count = (
            results[prompt_name] == results["true_category"]
        ).sum()

        accuracy = correct_count / len(results) * 100

        print("Valid labels:", valid_count, "of", len(results))
        print("Correct predictions:", correct_count)
        print(f"Accuracy: {accuracy:.2f}%")
        print("Total mock calls:", mock_llm._state["calls"])

    os.makedirs("outputs", exist_ok=True)

    results[
        ["ticket_id", "true_category", "zero_shot", "few_shot"]
    ].to_csv("outputs/ticket_classification.csv", index=False)

    wrong = results[results["few_shot"] != results["true_category"]]

    print("\nFew-shot incorrect tickets:")
    print(wrong[["ticket_id", "text", "true_category", "few_shot"]])

    print("\nClassification results saved successfully!")


if __name__ == "__main__":
    main()
