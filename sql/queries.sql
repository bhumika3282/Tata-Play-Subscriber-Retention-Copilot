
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


-- Q1. Revenue by plan
SELECT
    p.plan_id,
    p.plan_name,
    ROUND(SUM(r.amount_inr), 2) AS total_revenue,
    ROUND(AVG(r.amount_inr), 2) AS average_recharge,
    COUNT(DISTINCT s.subscriber_id) AS unique_subscribers
FROM plans p
JOIN subscribers s
    ON p.plan_id = s.plan_id
JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
WHERE LOWER(r.status) = 'success'
GROUP BY p.plan_id, p.plan_name
ORDER BY total_revenue DESC;


-- Q2. Subscribers who never successfully recharged
SELECT
    s.subscriber_id,
    s.city,
    s.plan_id
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND LOWER(r.status) = 'success'
WHERE r.subscriber_id IS NULL
ORDER BY s.subscriber_id;


-- Q3. City ranking using window functions
WITH subscriber_revenue AS (
    SELECT
        s.subscriber_id,
        s.city,
        COALESCE(
            SUM(
                CASE
                    WHEN LOWER(r.status) = 'success'
                    THEN r.amount_inr
                    ELSE 0
                END
            ), 0
        ) AS total_recharge
    FROM subscribers s
    LEFT JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
    GROUP BY s.subscriber_id, s.city
)
SELECT
    subscriber_id,
    city,
    total_recharge,
    RANK() OVER (
        PARTITION BY city
        ORDER BY total_recharge DESC
    ) AS city_rank,
    DENSE_RANK() OVER (
        PARTITION BY city
        ORDER BY total_recharge DESC
    ) AS dense_rank,
    ROW_NUMBER() OVER (
        PARTITION BY city
        ORDER BY total_recharge DESC, subscriber_id
    ) AS row_num
FROM subscriber_revenue
ORDER BY city, city_rank, subscriber_id;


-- Q4. TP00010 running total up to February 2026
SELECT
    subscriber_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (
        PARTITION BY subscriber_id
        ORDER BY recharge_date, recharge_id
        ROWS BETWEEN UNBOUNDED PRECEDING
        AND CURRENT ROW
    ) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010'
    AND recharge_date <= '2026-02-28'
ORDER BY recharge_date, recharge_id;
