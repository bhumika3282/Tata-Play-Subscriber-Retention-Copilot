
import pandas as pd

CUTOFF_DATE = pd.Timestamp("2026-03-31")


def build_subscriber_features(subscribers, recharges):
    """
    Create subscriber features and add six-month recharge behaviour.
    """

    subscribers = subscribers.copy()
    recharges = recharges.copy()

    # Convert recharge dates into datetime format
    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"]
    )

    # Use recharge records up to 31 March 2026
    recharges = recharges[
        recharges["recharge_date"] <= CUTOFF_DATE
    ].copy()

    # Count successful and failed recharges
    counts = (
        recharges
        .pivot_table(
            index="subscriber_id",
            columns="status",
            values="recharge_id",
            aggfunc="count",
            fill_value=0
        )
        .reindex(columns=["success", "failed"], fill_value=0)
    )

    counts = counts.rename(columns={
        "success": "n_success_6m",
        "failed": "n_failed_6m"
    })

    # Find the last successful recharge date
    last_success = (
        recharges[recharges["status"] == "success"]
        .groupby("subscriber_id")["recharge_date"]
        .max()
    )

    # Calculate days since last successful recharge
    recency = (
        CUTOFF_DATE - last_success
    ).dt.days.rename("recency_days")

    # Join recharge features with subscriber data
    subscribers = subscribers.merge(
        counts,
        on="subscriber_id",
        how="left"
    )

    subscribers = subscribers.merge(
        recency,
        on="subscriber_id",
        how="left"
    )

    # Subscribers with no recharge records get zero counts
    subscribers[["n_success_6m", "n_failed_6m"]] = (
        subscribers[["n_success_6m", "n_failed_6m"]]
        .fillna(0)
        .astype(int)
    )

    return subscribers
