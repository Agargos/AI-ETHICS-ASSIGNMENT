# AI Ethics Assignment: Fairness Audit using AI Fairness 360
# Author: Agargos Daah | TechRoots Africa | PLP Academy Kenya

# Install dependencies before running:
# pip install aif360 pandas numpy matplotlib scikit-learn

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from aif360.datasets import CompasDataset
from aif360.metrics import BinaryLabelDatasetMetric

print("🔍 Loading COMPAS dataset...")
compas = CompasDataset()

print("\n=== Fairness Audit Report ===")
metric = BinaryLabelDatasetMetric(
    compas,
    privileged_groups=[{'race': 1}],
    unprivileged_groups=[{'race': 0}]
)

print(f"Disparate Impact Ratio: {metric.disparate_impact():.3f}")
print(f"Statistical Parity Difference: {metric.statistical_parity_difference():.3f}")

compas_df, _ = compas.convert_to_dataframe()
compas_df['race'].value_counts().plot(kind='bar', color=['#4CAF50', '#F44336'])
plt.title('Distribution of Race in COMPAS Dataset')
plt.xlabel('Race')
plt.ylabel('Count')
plt.show()

print("\n✅ Audit complete. Review the chart and fairness metrics above.")
