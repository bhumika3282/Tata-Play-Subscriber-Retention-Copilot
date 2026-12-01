-- 1. Total subscribers and churn summary
SELECT
    COUNT(*) AS total_subscribers,
    SUM(churned) AS churned_subscribers,
    ROUND(100.0 * SUM(churned) / COUNT(*), 2) AS churn_rate_percentage
FROM subscribers;


-- 2. City-wise subscriber and churn analysis
SELECT
    city,
    COUNT(*) AS total_subscribers,
    SUM(churned) AS churned_subscribers,
    ROUND(100.0 * SUM(churned) / COUNT(*), 2) AS churn_rate_percentage
FROM subscribers
GROUP BY city
ORDER BY churn_rate_percentage DESC;


-- 3. Plan-wise subscriber distribution
SELECT
    plan_id,
    COUNT(*) AS subscriber_count,
    ROUND(AVG(monthly_recharge_inr), 2) AS average_monthly_recharge
FROM subscribers
GROUP BY plan_id
ORDER BY subscriber_count DESC;


-- 4. Recharge status summary
SELECT
    status,
    COUNT(*) AS recharge_count,
    ROUND(SUM(amount_inr), 2) AS total_amount_inr
FROM recharges
GROUP BY status
ORDER BY recharge_count DESC;


-- 5. Support ticket category summary
SELECT
    true_category,
    COUNT(*) AS ticket_count
FROM tickets
GROUP BY true_category
ORDER BY ticket_count DESC;