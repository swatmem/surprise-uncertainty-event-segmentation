"""
Reviewer response: do event boundaries form discrete clusters in prediction-measure space?

A reviewer asked whether the event boundaries fall into meaningful clusters in the
3D space of the prediction error measures (surprisal, entropy, Bayesian surprise),
suggesting k-means with k chosen by silhouette score, and -- if the data cluster
well -- averaging subsequent memory across boundaries within a cluster instead of
analysing each principal component separately (as in Figure 7).

This script tests that premise before acting on it. It clusters the event
boundaries in revision/Fig5D_Alt.csv (corrected token measures and event
segmentation; 111 boundaries), selects k by silhouette, and then checks the selected solution against
three things the silhouette score alone cannot rule out:

  1. an elliptical-Gaussian null -- k-means always returns clusters, so the
     question is whether the silhouette beats a single unimodal blob with the
     same covariance;
  2. bootstrap stability -- an unstable partition is not a finding;
  3. redundancy with PC1 -- a split that merely dichotomises a component the
     paper already analyses adds nothing.

Inputs (revision/):
    Fig5D_Alt.csv                          - boundary measures, recall and narrative label
    Fig5D_Alt_PrincipalComponentSpace.csv  - sign-anchored PC scores, same row order
Outputs (this folder):
    boundary_pem_clusters.csv  - each boundary's cluster and narrative
    plots/boundary_pem_space.[png|pdf] - the boundaries in measure space, coloured by
                                         narrative (the clustering statistics are printed,
                                         not plotted)
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf  # type: ignore
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3d projection)
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
REVISION = os.path.dirname(HERE)
ROOT = os.path.dirname(REVISION)
sys.path.append(ROOT)
from Constants import ALL_STORIES, PEMs

BOUND_DATA = os.path.join(REVISION, 'Fig5D_Alt.csv')
PC_PATH = os.path.join(REVISION, 'Fig5D_Alt_PrincipalComponentSpace.csv')
PLOT_DIR = os.path.join(HERE, 'plots')

K_RANGE = range(2, 11)
N_NULL = 1000          # elliptical-Gaussian null draws per k
N_BOOT = 500           # bootstrap resamples per k
RANDOM_STATE = 0

# Narrative colours match revision/fig7_continuous_pc (tab10 in ALL_STORIES order).
STORY_COLORS = dict(zip(ALL_STORIES, plt.cm.tab10.colors))


def load_boundaries() -> pd.DataFrame:
    """
    Load the per-boundary prediction measures, recall performance and narrative.

    Returns:
        pd.DataFrame: One row per event boundary, with the three prediction
            measures, the logit recall performance columns, and a 'story' column
            in ALL_STORIES naming (e.g. 'Scenario_49').
    """
    bound = pd.read_csv(BOUND_DATA)
    bound['story'] = bound['narrative'].str.replace(' ', '_')
    return bound


def silhouette_by_k(Z: np.ndarray) -> dict[int, float]:
    """
    Compute the silhouette score of the k-means solution for each k.

    Args:
        Z (np.ndarray): Standardised boundary x measure matrix.

    Returns:
        dict[int, float]: Silhouette score keyed by k.
    """
    scores = {}
    for k in K_RANGE:
        labels = KMeans(k, n_init=50, random_state=RANDOM_STATE).fit_predict(Z)
        scores[k] = silhouette_score(Z, labels)
    return scores


def null_silhouettes(Z: np.ndarray) -> dict[int, np.ndarray]:
    """
    Build a null distribution of silhouette scores from a single elliptical Gaussian.

    k-means partitions any point cloud, so a silhouette score is only evidence of
    clustering if it exceeds what the same procedure returns on unimodal data with
    matching mean and covariance.

    Args:
        Z (np.ndarray): Standardised boundary x measure matrix.

    Returns:
        dict[int, np.ndarray]: Null silhouette scores keyed by k.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    mu, cov = Z.mean(axis=0), np.cov(Z, rowvar=False)
    null: dict[int, list[float]] = {k: [] for k in K_RANGE}
    for _ in range(N_NULL):
        draw = StandardScaler().fit_transform(
            rng.multivariate_normal(mu, cov, size=Z.shape[0]))
        for k in K_RANGE:
            labels = KMeans(k, n_init=10, random_state=RANDOM_STATE).fit_predict(draw)
            null[k].append(silhouette_score(draw, labels))
    return {k: np.asarray(v) for k, v in null.items()}


def bootstrap_stability(Z: np.ndarray) -> dict[int, float]:
    """
    Measure how reproducible each k-means solution is under resampling.

    Args:
        Z (np.ndarray): Standardised boundary x measure matrix.

    Returns:
        dict[int, float]: Mean adjusted Rand index between the full-sample
            labelling and the labelling refit on each bootstrap resample.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    stability = {}
    for k in K_RANGE:
        base = KMeans(k, n_init=50, random_state=RANDOM_STATE).fit_predict(Z)
        aris = []
        for _ in range(N_BOOT):
            idx = rng.choice(len(Z), len(Z), replace=True)
            refit = KMeans(k, n_init=20, random_state=RANDOM_STATE).fit_predict(Z[idx])
            aris.append(adjusted_rand_score(base[idx], refit))
        stability[k] = float(np.mean(aris))
    return stability


def cluster_recall_model(bound: pd.DataFrame, recall_col: str = 'recall_perf_all'):
    """
    Test whether recall performance differs between boundary clusters.

    Uses a linear mixed effects model with narrative as a random intercept, so
    that a cluster difference is not driven by clusters loading unevenly onto
    more- or less-memorable narratives.

    Args:
        bound (pd.DataFrame): Boundary table with 'cluster' and 'story' columns.
        recall_col (str): Which recall performance column to model.

    Returns:
        The fitted statsmodels mixed effects result.
    """
    model = smf.mixedlm(f'{recall_col} ~ C(cluster)', bound, groups=bound['story'])
    return model.fit()


def plot_boundary_space(Z: np.ndarray, bound: pd.DataFrame) -> plt.Figure:
    """
    Plot the event boundaries in the 3D space of the z-scored prediction measures,
    coloured by narrative.

    Args:
        Z (np.ndarray): Standardised boundary x measure matrix (surprisal, entropy,
            Bayesian surprise).
        bound (pd.DataFrame): Boundary table with a 'story' column.

    Returns:
        plt.Figure: The figure.
    """
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(projection='3d')
    for story in ALL_STORIES:
        m = (bound['story'] == story).to_numpy()
        ax.scatter(Z[m, 0], Z[m, 1], Z[m, 2], s=95, color=STORY_COLORS[story],
                   edgecolor='k', linewidth=0.6, alpha=0.85, depthshade=False,
                   label=f'{story.replace("_", " ")} (n={int(m.sum())})')
    ax.set_xlabel('Surprisal (z)', fontsize=15, labelpad=12)
    ax.set_ylabel('Entropy (z)', fontsize=15, labelpad=12)
    ax.set_zlabel('Bayesian surprise (z)', fontsize=15, labelpad=12)
    ax.tick_params(labelsize=13)

    # Draw the box as a cube; each axis keeps its own data range so the points fill it.
    ax.set_box_aspect((1, 1, 1), zoom=0.8)  # zoom < 1 keeps the z-axis label from being clipped

    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor('white')
        axis.pane.set_edgecolor('#9a9a9a')
        axis._axinfo['grid'].update(color='#b5b5b5', linewidth=1.2)
    ax.view_init(elev=18, azim=-58)
    fig.suptitle(f'Event boundaries in prediction-measure space (n = {len(bound)})', fontsize=16, y=0.97)
    # Legend below the cube so it does not overlap the box.
    fig.legend(*ax.get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(0.5, 0.02),
               ncol=2, frameon=False, fontsize=13, columnspacing=1.5)
    fig.subplots_adjust(left=0.0, right=0.94, bottom=0.13, top=1.02)
    return fig


def main() -> None:
    """Run the clustering diagnostics, report the statistics, and save the figure."""
    bound = load_boundaries()
    assert set(bound['story']) == set(ALL_STORIES), sorted(set(bound['story']))
    Z = StandardScaler().fit_transform(bound[PEMs].values)
    print(f'{len(bound)} event boundaries: {bound["story"].value_counts(sort=False).to_dict()}')

    observed = silhouette_by_k(Z)
    null = null_silhouettes(Z)
    stability = bootstrap_stability(Z)
    best_k = max(observed, key=observed.get)

    print('\n=== silhouette, null comparison, stability ===')
    print(f'{"k":>3} {"observed":>9} {"null mean":>10} {"null p95":>9} {"p":>7} {"ARI":>7}')
    for k in K_RANGE:
        p = float((null[k] >= observed[k]).mean())
        print(f'{k:>3} {observed[k]:>9.3f} {null[k].mean():>10.3f} '
              f'{np.percentile(null[k], 95):>9.3f} {p:>7.3f} {stability[k]:>7.3f}')

    bound['cluster'] = KMeans(best_k, n_init=50, random_state=RANDOM_STATE).fit_predict(Z)
    print(f'\nbest k by silhouette = {best_k} (silhouette {observed[best_k]:.3f}, '
          f'null p = {float((null[best_k] >= observed[best_k]).mean()):.3f}, '
          f'ARI {stability[best_k]:.3f})')

    print('\n=== cluster profile (z-scored measure means) ===')
    print(pd.DataFrame(Z, columns=PEMs).groupby(bound['cluster']).mean().round(2).to_string())

    print('\n=== cluster x narrative composition ===')
    print(pd.crosstab(bound['cluster'], bound['story']).to_string())

    # Is the partition redundant with PC1? Use the saved sign-anchored PC1, after
    # checking that it is the PCA of these z-scored measures.
    pc1 = pd.read_csv(PC_PATH).iloc[:, 0].to_numpy()
    refit = PCA(n_components=1).fit_transform(Z)[:, 0]
    print(f'\n|r| between saved PC1 and a refit PCA: {abs(np.corrcoef(pc1, refit)[0, 1]):.4f}')
    ari_pc1 = adjusted_rand_score(bound['cluster'], (pc1 > 0).astype(int))
    print(f'\nARI between cluster labels and a PC1>0 split: {ari_pc1:.3f}')
    print('cluster means on PC1: '
          f'{[round(float(pc1[bound["cluster"] == c].mean()), 2) for c in range(best_k)]}')

    print('\n=== recall by cluster (LME, narrative random intercept) ===')
    print(cluster_recall_model(bound).summary())

    os.makedirs(PLOT_DIR, exist_ok=True)
    fig = plot_boundary_space(Z, bound)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(PLOT_DIR, f'boundary_pem_space.{ext}'), dpi=300,
                    bbox_inches='tight', facecolor='white')
    bound.to_csv(os.path.join(HERE, 'boundary_pem_clusters.csv'), index=False)
    print(f'\nsaved {HERE}/boundary_pem_clusters.csv and plots/boundary_pem_space.[png|pdf]')


if __name__ == '__main__':
    main()
    plt.show()
