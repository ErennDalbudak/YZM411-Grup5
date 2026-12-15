import matplotlib.pyplot as plt
import numpy as np

yontemler = [
    "Yalnız fc\n(18,9K param.)",
    "Layer 4 + fc\n(8,4M param.)",
    "Layer 3 + 4 + fc\n(10,5M param.)"
]
acc_degerleri = [79.03, 84.76, 84.76]
f1_degerleri = [78.63, 84.53, 84.41]

x = np.arange(len(yontemler))
genislik = 0.35

fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=300)
rects1 = ax.bar(x - genislik/2, acc_degerleri, genislik, label="Accuracy", color="#1f77b4")
rects2 = ax.bar(x + genislik/2, f1_degerleri, genislik, label="Macro-F1", color="#ff7f0e")

ax.set_ylabel("Kontrol (%)", fontsize=11)
ax.set_xticks(x)
ax.set_xticklabels(yontemler, fontsize=10.5)
ax.set_ylim(0, 110)
ax.legend(loc="upper right", frameon=True, fontsize=10)

for rect in rects1:
    h = rect.get_height()
    ax.annotate(f"{h:.2f}",
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=10)

for rect in rects2:
    h = rect.get_height()
    ax.annotate(f"{h:.2f}",
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=10)

plt.tight_layout()
plt.savefig("d1_katman_grafigi.png", dpi=300)
plt.show()