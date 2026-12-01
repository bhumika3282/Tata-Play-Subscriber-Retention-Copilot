import os
import json
import pandas as pd
import mock_llm
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from llm_client import call_llm
"""Extract structured support ticket information using Pydantic."""

from typing import Optional, Literal
from pydantic import BaseModel, Field, ValidationError


class TicketRecord(BaseModel):
    """Validated structure for a customer support ticket."""

    subscriber_id: Optional[str] = None
    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other"
    ]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool

# Test 1: Valid record with urgency as a string
print("TEST 1: Valid record")

record = TicketRecord(
    subscriber_id="TP00123",
    category="billing",
    urgency="3",
    wants_refund=True
)

print(record)
print("Urgency type:", type(record.urgency))


# Test 2: Invalid urgency
print("\nTEST 2: Invalid urgency")

try:
    TicketRecord(
        subscriber_id="TP00123",
        category="billing",
        urgency=9,
        wants_refund=True
    )
except ValidationError as e:
    for error in e.errors():
        print("Field:", error["loc"])
        print("Error type:", error["type"])


# Test 3: Invalid category
print("\nTEST 3: Invalid category")

try:
    TicketRecord(
        subscriber_id="TP00123",
        category="refund",
        urgency=3,
        wants_refund=True
    )
except ValidationError as e:
    for error in e.errors():
        print("Field:", error["loc"])
        print("Error type:", error["type"])

def llm_function(prompt_value):
    """Send LangChain messages to the LLM client."""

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


# Create Pydantic output parser
parser = PydanticOutputParser(pydantic_object=TicketRecord)


# Create extraction prompt
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """TICKET EXTRACTOR

Extract the subscriber ID, category, urgency and refund preference
from the customer support ticket.

Follow these output instructions:
{format_instructions}"""
    ),
    ("human", "{ticket}")
]).partial(
    format_instructions=parser.get_format_instructions()
)


# Create extraction chain
chain = prompt | llm_function | parser

def extract_ticket(ticket_text):
    """Extract a ticket record and retry up to two times after validation errors."""

    messages = [
        {
            "role": "system",
            "content": "TICKET EXTRACTOR\n" + parser.get_format_instructions()
        },
        {
            "role": "user",
            "content": ticket_text
        }
    ]

    for attempt in range(1, 4):
        try:
            response = call_llm(messages)

            # Validate the LLM response
            record = parser.parse(response)

            return {
                "status": "valid",
                "attempts": attempt,
                "record": record
            }

        except Exception as e:
            if attempt == 3:
                return {
                    "status": "manual_review",
                    "attempts": attempt,
                    "record": None
                }

            messages.append({
                "role": "assistant",
                "content": response if "response" in locals() else ""
            })

            messages.append({
                "role": "user",
                "content": "VALIDATION ERROR: " + str(e)
            })

def main():
    """Process all tickets and save validated extraction results."""

    tickets = pd.read_csv("data/raw/tickets.csv")

    # Reset mock before processing all 150 tickets
    mock_llm.reset()

    os.makedirs("outputs", exist_ok=True)

    output_path = "outputs/ticket_extraction.jsonl"

    valid_count = 0
    manual_count = 0

    with open(output_path, "w", encoding="utf-8") as file:

        for _, row in tickets.iterrows():

            result = extract_ticket(str(row["text"]))

            if result["status"] == "valid":
                valid_count += 1
                record_json = result["record"].model_dump_json()
            else:
                manual_count += 1
                record_json = None

            output = {
                "ticket_id": row["ticket_id"],
                "status": result["status"],
                "attempts": result["attempts"],
                "record": record_json
            }

            file.write(json.dumps(output) + "\n")

    print("\nTICKET EXTRACTION SUMMARY")
    print("Total tickets:", len(tickets))
    print("Valid records:", valid_count)
    print("Manual review:", manual_count)
    print("Total mock calls:", mock_llm._state["calls"])
    print("Output saved:", output_path)


if __name__ == "__main__":
    main()
