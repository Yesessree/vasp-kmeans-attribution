import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


def k_selection(sweep, path):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    for a, col, t in zip(ax, ["inertia", "silhouette", "davies_bouldin"],
                         ["Elbow (inertia)", "Silhouette (higher better)", "Davies-Bouldin (lower better)"]):
        a.plot(sweep["k"], sweep[col], marker="o", color="#ED771F"); a.set_title(t); a.set_xlabel("k")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def centroid_heatmap(centroids, attribution, path):
    fig, ax = plt.subplots(figsize=(1 + 0.55 * len(centroids.columns), 1 + 0.45 * len(centroids)))
    im = ax.imshow(centroids.values, cmap="RdBu_r", vmin=-3, vmax=3, aspect="auto")
    ax.set_xticks(range(len(centroids.columns))); ax.set_xticklabels(centroids.columns, rotation=75, ha="right", fontsize=8)
    ax.set_yticks(range(len(centroids)))
    ax.set_yticklabels([f"C{i}: {attribution.loc[i, 'attributed_type']}" for i in centroids.index], fontsize=8)
    fig.colorbar(im, ax=ax, label="z-score"); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def confusion(cm, labels, path):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.imshow(cm, cmap="Oranges")
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i][j], ha="center", va="center", fontsize=8)
    ax.set_xlabel("Attributed"); ax.set_ylabel("Confirmed (evaluation only)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def pca_scatter(Z, clusters, path):
    xy = PCA(2, random_state=0).fit_transform(Z)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(xy[:, 0], xy[:, 1], c=clusters, cmap="tab20", s=10)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_title("Wallet clusters (PCA view)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
