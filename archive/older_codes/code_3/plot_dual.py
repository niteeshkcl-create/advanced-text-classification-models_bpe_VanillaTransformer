import matplotlib.pyplot as plt

# Data
n_vals = [6, 7, 8, 9, 10, 11, 12, 13]
acc_vals = [82.25, 83.15, 84.06, 84.58, 85.26, 87.38, 86.98, 85.86]
perp_vals = [3.47, 3.59, 4.06, 4.94, 6.39, 8.64, 11.93, 16.54]

fig, ax1 = plt.subplots(figsize=(10, 6))

# Accuracy Plot (Primary Y-axis)
color = 'tab:blue'
ax1.set_xlabel('N-gram Order (N)', fontsize=12)
ax1.set_ylabel('Validation Accuracy (%)', color=color, fontsize=12)
ax1.plot(n_vals, acc_vals, color=color, marker='o', linewidth=2, label='Accuracy')
ax1.tick_params(axis='y', labelcolor=color)
ax1.set_xticks(n_vals)
ax1.grid(True, linestyle='--', alpha=0.5)

# Perplexity Plot (Secondary Y-axis)
ax2 = ax1.twinx()
color = 'tab:red'
ax2.set_ylabel('Perplexity', color=color, fontsize=12)
ax2.plot(n_vals, perp_vals, color=color, marker='s', linestyle='--', linewidth=2, label='Perplexity')
ax2.tick_params(axis='y', labelcolor=color)

# Annotation for Peak Accuracy
ax1.annotate(f'Peak: 87.38%', xy=(11, 87.38), xytext=(11.5, 87.5),
             arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=5))

plt.title('Hybrid Model: Accuracy vs. Perplexity ($N=6$ to $13$)', fontsize=14)
fig.tight_layout()

plt.savefig('hybrid_dual_metrics_plot.png')
print("Plot saved as 'hybrid_dual_metrics_plot.png'")
