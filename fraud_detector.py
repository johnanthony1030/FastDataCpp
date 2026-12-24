import numpy as np
import fast_stats

np.random.seed(42)
transactions = np.random.normal(loc=15000, scale=3000, size=1_000_000)

fraud_indices = [125_000, 540_000, 890_000]
transactions[fraud_indices] = [185_000, 240_000, 310_000]

z_scores = fast_stats.rolling_zscore(transactions, window=50)
alerts = np.where(np.abs(z_scores) > 4.0)[0]

print(f"Scanned {len(transactions):,} transactions in C++.")
print(f"Fraud alerts triggered at indices: {alerts}")
for idx in alerts:
    print(f" -> Row {idx:,}: NGN {transactions[idx]:,.2f} (Z-Score: {z_scores[idx]:.2f})")
