
import json
import sqlite3
from typing import Literal

import numpy as np
import pandas as pd
import joblib

from pydantic import BaseModel, ValidationError

from features import build_subscriber_features
from rag_policy import (
    load_policy_chunks,
    create_vector_database,
    retrieve
)
from llm_client import call_llm


# --------------------------------------------------
# 1. Retention Brief Model
# --------------------------------------------------

class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


# --------------------------------------------------
# 2. Project Paths
# --------------------------------------------------

DB_PATH = "data/tata_play.db"
MODEL_PATH = "outputs/churn_model.joblib"
PRIORITY_PATH = "outputs/retention_priority.csv"
SEGMENTS_PATH = "outputs/segments.csv"
OUTPUT_PATH = "outputs/retention_briefs.jsonl"


# --------------------------------------------------
# 3. Load Models and Data
# --------------------------------------------------

churn_model = joblib.load(MODEL_PATH)

priority_df = pd.read_csv(PRIORITY_PATH)

segments_df = pd.read_csv(SEGMENTS_PATH)

policy_chunks = load_policy_chunks()

collection = create_vector_database(policy_chunks)

print("Retention Copilot initialized successfully!")
print("Priority subscribers:", len(priority_df))
print("Policy chunks:", len(policy_chunks))


# --------------------------------------------------
# 4. Get Subscriber Data
# --------------------------------------------------

def get_subscriber_data(subscriber_id):
    """Fetch subscriber and recharge records from SQLite."""

    conn = sqlite3.connect(DB_PATH)

    try:
        subscribers = pd.read_sql_query(
            "SELECT * FROM subscribers WHERE subscriber_id = ?",
            conn,
            params=(subscriber_id,)
        )

        recharges = pd.read_sql_query(
            "SELECT * FROM recharges WHERE subscriber_id = ?",
            conn,
            params=(subscriber_id,)
        )

    finally:
        conn.close()

    if subscribers.empty:
        raise ValueError(
            f"Subscriber not found: {subscriber_id}"
        )

    return subscribers, recharges


# --------------------------------------------------
# 5. Build Subscriber Features
# --------------------------------------------------

def get_subscriber_features(subscriber_id):
    """Build model features using shared Part B function."""

    subscribers, recharges = get_subscriber_data(
        subscriber_id
    )

    featured_data = build_subscriber_features(
        subscribers,
        recharges
    )

    # Replace missing values
    featured_data = featured_data.replace({
        None: np.nan
    })

    # Standardize auto_renew values
    featured_data["auto_renew"] = (
        featured_data["auto_renew"].replace({
            "n": "No",
            "y": "Yes"
        })
    )

    return featured_data


# --------------------------------------------------
# 6. Predict Churn
# --------------------------------------------------

def predict_churn(subscriber_id):
    """Predict churn probability and verify against Part B."""

    features = get_subscriber_features(subscriber_id)

    # Use exact model feature order
    model_features = churn_model.feature_names_in_

    X = features[list(model_features)].copy()

    probability = churn_model.predict_proba(X)[0][1]

    # Verify against saved Part B prediction
    stored = priority_df[
        priority_df["subscriber_id"] == subscriber_id
    ]

    if stored.empty:
        raise ValueError(
            "Subscriber missing from priority CSV"
        )

    expected_probability = stored.iloc[0][
        "churn_probability"
    ]

    assert round(probability, 4) == round(
        expected_probability, 4
    ), (
        f"Prediction mismatch for {subscriber_id}: "
        f"calculated={probability:.6f}, "
        f"expected={expected_probability:.6f}"
    )

    # Assign risk band
    if probability >= 0.40:
        risk_band = "High"
    elif probability >= 0.20:
        risk_band = "Medium"
    else:
        risk_band = "Low"

    return probability, risk_band


# --------------------------------------------------
# 7. Get Customer Segment
# --------------------------------------------------

def get_customer_segment(subscriber_id):

    segment = segments_df[
        segments_df["subscriber_id"] == subscriber_id
    ]

    if segment.empty:
        return "Unknown"

    return str(segment.iloc[0]["segment_name"])
# --------------------------------------------------
# 8. Retrieve Retention Policy
# --------------------------------------------------
# --------------------------------------------------
# Retrieve Retention Policy
# --------------------------------------------------

def get_retention_policy(
    risk_band,
    tenure_months,
    n_failed
):
    """Retrieve relevant retention policy chunks."""

    query = (
        f"retention offer for a {risk_band} risk subscriber "
        f"with {tenure_months} months tenure and "
        f"{n_failed} failed recharges"
    )

    results = retrieve(
        query,
        collection,
        k=3
    )

    return results
def generate_retention_brief(
    subscriber_id,
    risk_band,
    tenure_months,
    n_failed,
    segment,
    policy_results
):
    """Generate a structured retention recommendation."""

    policy_context = "\n\n".join(
        [
            f"[{item['source']}] {item['text']}"
            for item in policy_results
        ]
    )

    system_prompt = """
You are a Tata Play subscriber retention assistant.

Generate a RETENTION BRIEF using only the supplied
subscriber facts and policy context.

Return only a valid JSON object with these fields:
subscriber_id
risk_band
recommended_action
policy_source

Do not invent policy rules.
If the subscriber is Medium or Low risk, recommend
monitoring without an offer unless the policy context
specifically allows an exception.

Follow all eligibility conditions in the policy.
"""

    user_prompt = f"""
subscriber_id: {subscriber_id}
risk_band: {risk_band}
tenure_months: {tenure_months}
failed_recharges_6m: {n_failed}
segment: {segment}

POLICY CONTEXT:

{policy_context}
"""

    messages = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": user_prompt
        }
    ]

    response = call_llm(
        messages,
        temperature=0.0,
        max_tokens=500
    )

    try:
        brief = RetentionBrief.model_validate_json(
            response
        )

    except ValidationError:

        retry_prompt = (
            user_prompt
            + "\n\nReturn a valid JSON object only. "
            "Include all required fields."
        )

        retry_messages = [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": retry_prompt
            }
        ]

        response = call_llm(
            retry_messages,
            temperature=0.0,
            max_tokens=500
        )

        brief = RetentionBrief.model_validate_json(
            response
        )

    # Validate subscriber and risk consistency
    if brief.subscriber_id != subscriber_id:
        raise ValueError("Subscriber ID mismatch")

    if brief.risk_band != risk_band:
        raise ValueError("Risk band mismatch")

    if "retention_offers_policy.txt" not in brief.policy_source:
        raise ValueError("Invalid policy source")

    return brief


def build_brief(subscriber_id):
    """Build a complete retention brief for one subscriber."""

    features = get_subscriber_features(subscriber_id)

    probability, risk_band = predict_churn(
        subscriber_id
    )

    tenure_months = int(
        features.iloc[0]["tenure_months"]
    )

    n_failed = int(
        features.iloc[0]["n_failed_6m"]
    )

    segment = get_customer_segment(
        subscriber_id
    )

    policy_results = get_retention_policy(
        risk_band,
        tenure_months,
        n_failed
    )

    brief = generate_retention_brief(
        subscriber_id,
        risk_band,
        tenure_months,
        n_failed,
        segment,
        policy_results
    )

    result = {
        "subscriber_id": subscriber_id,
        "churn_probability": float(probability),
        "risk_band": risk_band,
        "tenure_months": tenure_months,
        "failed_recharges_6m": n_failed,
        "segment": segment,
        "brief": brief.model_dump()
    }

    # Save result as JSONL
    with open(
        OUTPUT_PATH,
        "a",
        encoding="utf-8"
    ) as file:
        file.write(
            json.dumps(result) + "\n"
        )

    return result


# --------------------------------------------------
# 11. Test the Copilot
# --------------------------------------------------


if __name__ == "__main__":

    # Clear previous test results
    open(OUTPUT_PATH, "w", encoding="utf-8").close()

    print("\nGENERATING RETENTION BRIEFS FOR 15 SUBSCRIBERS")

    successful = 0
    failed = 0

    for subscriber_id in priority_df["subscriber_id"].astype(str):

        try:
            result = build_brief(subscriber_id)

            successful += 1

            print(
                f"{subscriber_id}: "
                f"{result['risk_band']} risk - "
                f"Brief generated successfully"
            )

        except Exception as error:
            failed += 1

            print(
                f"{subscriber_id}: ERROR - {error}"
            )

    print("\nRETENTION COPILOT SUMMARY")
    print("Total subscribers:", len(priority_df))
    print("Successful briefs:", successful)
    print("Failed briefs:", failed)
    print("Saved file:", OUTPUT_PATH)
