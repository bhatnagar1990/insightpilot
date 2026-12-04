# Metric definitions

## Revenue
Revenue is the sum of quantity x unit_price x (1 - discount) over order lines whose order status is `completed`.
Cancelled and refunded orders are excluded from revenue.

## Average order value (AOV)
Average order value is total revenue divided by the number of distinct completed orders in the same period.

## Active customer
A customer is active in a period if they placed at least one completed order in that period.

## Churned customer
A customer is churned if they were active in the previous fiscal year but placed no completed order in the current fiscal year.

## Discount rate
Discount rate is the revenue-weighted average of the `discount` column on completed order lines.
