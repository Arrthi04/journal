import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

# -----------------------------------------------------------
# Create dummy ROC curves (replace with your model data)
# -----------------------------------------------------------

# Fake prediction scores for demonstration
y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1, 0, 1])

models = {
    "CNN [42]": np.array([0.1, 0.4, 0.35, 0.8, 0.2, 0.9, 0.3, 0.75, 0.5, 0.85]),
    "CNN [43]": np.array([0.15, 0.45, 0.37, 0.83, 0.25, 0.88, 0.32, 0.7, 0.52, 0.80]),
    "Faster R-CNN [44]": np.array([0.12, 0.43, 0.36, 0.82, 0.22, 0.87, 0.31, 0.72, 0.51, 0.83]),
    "SVM [45]": np.array([0.18, 0.48, 0.40, 0.78, 0.29, 0.84, 0.35, 0.69, 0.54, 0.79]),
    "Proposed CNN": np.array([0.11, 0.42, 0.34, 0.88, 0.21, 0.92, 0.33, 0.76, 0.53, 0.90]),
    "Proposed SVM": np.array([0.10, 0.41, 0.33, 0.89, 0.20, 0.93, 0.32, 0.77, 0.55, 0.91]),
}

# Colors for each model
colors = ['blue', 'orange', 'green', 'red', 'purple', 'brown']

# -----------------------------------------------------------
# Plot ROC Curve
# -----------------------------------------------------------
plt.figure(figsize=(8, 6))

for (label, preds), color in zip(models.items(), colors):
    fpr, tpr, _ = roc_curve(y_true, preds)
    auc_value = auc(fpr, tpr)
    plt.plot(fpr, tpr, color=color, label=f"{label} [AUC = {auc_value:.2f}]")

# Random classifier line
plt.plot([0, 1], [0, 1], linestyle='--', color='black', 
         label="Random Classifier [AUC = 0.50]")

# -----------------------------------------------------------
# Graph formatting
# -----------------------------------------------------------
plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# ----------------------CONFUSION MATRIX

import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# -------------------------------------------
# Confusion matrix values (from your image)
# -------------------------------------------
# Actual = rows, Predicted = columns
cm = np.array([
    [456, 24],   # Actual Contaminated
    [32, 448]    # Actual Clean
])

# Labels
labels = ["Contaminated", "Clean"]

# -------------------------------------------
# Plot heatmap
# -------------------------------------------
plt.figure(figsize=(6, 5))
ax = sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=labels, yticklabels=labels,
    cbar=True, square=True
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()
