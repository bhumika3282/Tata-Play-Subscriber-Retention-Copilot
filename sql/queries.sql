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
    SUM(r.amount_inr) AS total_revenue
FROM plans p
JOIN subscribers s ON p.plan_id = s.plan_id
JOIN recharges r ON s.subscriber_id = r.subscriber_id
WHERE r.status = 'SUCCESS'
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
    AND r.status = 'SUCCESS'
WHERE r.subscriber_id IS NULL;


-- Q3. City ranking by subscriber count
SELECT
    city,
    COUNT(*) AS total_subscribers,
    RANK() OVER (ORDER BY COUNT(*) DESC) AS city_rank,
    DENSE_RANK() OVER (ORDER BY COUNT(*) DESC) AS dense_city_rank,
    ROW_NUMBER() OVER (ORDER BY COUNT(*) DESC) AS row_num
FROM subscribers
GROUP BY city;


-- Q4. Running recharge total for subscriber TP00010
SELECT
    subscriber_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (
        PARTITION BY subscriber_id
        ORDER BY recharge_date
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010'
ORDER BY recharge_date;