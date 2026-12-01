
import pandas as pd

# Load raw datasets
raw_subscribers = pd.read_csv("data/raw/subscribers.csv")
raw_recharges = pd.read_csv("data/raw/recharges.csv")
raw_tickets = pd.read_csv("data/raw/tickets.csv")

# Load cleaned datasets
clean_subscribers = pd.read_csv("data/cleaned/subscribers_clean.csv")
clean_recharges = pd.read_csv("data/cleaned/recharges_clean.csv")
clean_tickets = pd.read_csv("data/cleaned/tickets_clean.csv")

# Create audit summary
summary = {
    "Dataset": ["Subscribers", "Recharges", "Tickets"],
    "Raw Rows": [
        len(raw_subscribers),
        len(raw_recharges),
        len(raw_tickets)
    ],
    "Raw Duplicates": [
        raw_subscribers.duplicated().sum(),
        raw_recharges.duplicated().sum(),
        raw_tickets.duplicated().sum()
    ],
    "Cleaned Rows": [
        len(clean_subscribers),
        len(clean_recharges),
        len(clean_tickets)
    ]
}

report = pd.DataFrame(summary)

print("DATA AUDIT SUMMARY")
print(report.to_string(index=False))

# Save report
report.to_csv("data/cleaned/audit_summary.csv", index=False)

print("\nAudit report saved successfully!")
