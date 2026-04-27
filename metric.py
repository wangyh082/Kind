import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.neighbors import NearestNeighbors

# =========================
# CHAOS
# =========================
def chaos_score(labels, coords, min_count=2, normalize="used"):
    """
    CHAOS: intra-cluster 1NN average distance (lower => more spatially continuous).
    normalize:
      - "used": divide by number of points that participate (recommended)
      - "all" : divide by total N
    """
    labels = pd.Series(labels).astype("category")
    coords = np.asarray(coords, dtype=float)
    N = len(labels)

    total = 0.0
    n_used = 0

    for c in labels.cat.categories:
        idx = np.where(labels.values == c)[0]
        m = len(idx)
        if m < min_count:
            continue

        Xc = coords[idx]
        nn = NearestNeighbors(n_neighbors=2, metric="euclidean")  # m>=2
        nn.fit(Xc)
        dists, _ = nn.kneighbors(Xc)  # (m,2): [self, 1NN]
        total += float(dists[:, 1].sum())
        n_used += m

    if normalize == "used":
        denom = max(n_used, 1)
    elif normalize == "all":
        denom = max(N, 1)
    else:
        raise ValueError("normalize must be 'used' or 'all'.")

    return float(total / denom)


# =========================
# LISI (R first, fallback to python)
# =========================
def lisi_spatial_r_first(labels, coords, perplexity=30, k_fallback=30):
    labels = pd.Series(labels).astype("category")
    coords = np.asarray(coords, dtype=float)
    N, D = coords.shape[0], coords.shape[1]

    try:
        import rpy2.robjects as ro
        from rpy2.robjects.packages import importr
        from rpy2.robjects.vectors import StrVector, FloatVector
        from rpy2.robjects.conversion import localconverter
        from rpy2.robjects import default_converter
        from rpy2.robjects import pandas2ri

        lisi_pkg = importr("lisi")

        # coords -> R numeric matrix (manual)
        X_vec = FloatVector(np.asarray(coords, order="F").ravel(order="F"))
        X_r = ro.r["matrix"](X_vec, nrow=N, ncol=D)

        # meta -> R data.frame
        meta = pd.DataFrame({"label": labels.astype(str).to_numpy()})
        with localconverter(default_converter + pandas2ri.converter):
            meta_r = ro.conversion.py2rpy(meta)

        res = lisi_pkg.compute_lisi(X_r, meta_r, StrVector(["label"]), perplexity=int(perplexity))

        with localconverter(default_converter + pandas2ri.converter):
            res_pd = ro.conversion.rpy2py(res)

        per_spot = np.asarray(res_pd["label"], dtype=float)
        return float(np.mean(per_spot)), per_spot, "R"

    except Exception:
        # python fallback: kNN inverse Simpson 1/sum p(c)^2
        k_use = int(min(k_fallback, max(N - 1, 1)))
        nn = NearestNeighbors(n_neighbors=k_use + 1, metric="euclidean")
        nn.fit(coords)
        _, idx = nn.kneighbors(coords)
        idx = idx[:, 1:]  # drop self

        y = labels.cat.codes.to_numpy()
        K = len(labels.cat.categories)

        counts = np.zeros((N, K), dtype=float)
        rows = np.repeat(np.arange(N), idx.shape[1])
        cols = y[idx.reshape(-1)]
        np.add.at(counts, (rows, cols), 1.0)

        denom = counts.sum(axis=1, keepdims=True)
        denom[denom == 0] = 1.0
        p = counts / denom

        lisi = 1.0 / np.maximum((p * p).sum(axis=1), 1e-12)
        return float(np.mean(lisi)), lisi, "python_fallback"


# =========================
# Moran’s I (Squidpy, for clustered cell types)
# =========================
def moran_cluster_spatial_squidpy(
    X,
    labels,
    coords,
    k=5,
    min_count=2,
    n_perms=100,
    sym_graph=True,
    size_weighted=True,
    return_per_cluster=False,
    return_debug=False,
):
    X = np.asarray(X)
    coords = np.asarray(coords, dtype=float)
    labels = pd.Series(labels).astype("category")

    N = coords.shape[0]
    if X.shape[0] != N or len(labels) != N:
        raise ValueError(f"Length mismatch: X {X.shape[0]}, labels {len(labels)}, coords {N}.")
    if N < 3:
        raise ValueError("Need at least 3 samples/spots.")

    import anndata as ad
    import squidpy as sq

    # categories (keep both raw + str names)
    cats_raw = list(labels.cat.categories)                # keep original dtype
    cats_str = [str(c) for c in cats_raw]                 # for dict keys/output
    y = labels.cat.codes.to_numpy()                       # 0..K-1
    K = len(cats_raw)

    # one-hot indicators (N,K)
    onehot = np.zeros((N, K), dtype=np.float32)
    onehot[np.arange(N), y] = 1.0

    adata_tmp = ad.AnnData(X=onehot)
    # IMPORTANT: var_names must match what we will index later
    adata_tmp.var_names = pd.Index([f"cluster_{c}" for c in cats_str])
    adata_tmp.obsm["spatial"] = coords

    # spatial kNN graph
    sq.gr.spatial_neighbors(adata_tmp, coord_type="generic", n_neighs=int(k), delaunay=False)

    if sym_graph:
        conn = adata_tmp.obsp["spatial_connectivities"]
        adata_tmp.obsp["spatial_connectivities"] = conn.maximum(conn.T)

    n_perms = int(n_perms)
    if n_perms <= 0:
        n_perms = 1

    sq.gr.spatial_autocorr(
        adata_tmp, mode="moran", genes=adata_tmp.var_names, n_perms=n_perms, n_jobs=1
    )

    df = adata_tmp.uns["moranI"]
    I_series = df["I"]

    # --- robust cluster sizes via bincount on codes (no dtype mismatch)
    sizes_arr = np.bincount(y, minlength=K)  # size per cluster id

    per = {}
    sizes = {}
    skipped = {}

    for cid, c_name in enumerate(cats_str):
        cnt = int(sizes_arr[cid])
        sizes[c_name] = cnt
        if cnt < min_count:
            skipped[c_name] = cnt
            continue
        key = f"cluster_{c_name}"
        if key in I_series.index:
            per[c_name] = float(I_series.loc[key])

    if len(per) == 0:
        moran_weighted = np.nan
        moran_mean = np.nan
    else:
        vals = np.array(list(per.values()), dtype=float)
        moran_mean = float(np.mean(vals))

        if size_weighted:
            w = np.array([sizes[c] for c in per.keys()], dtype=float)
            moran_weighted = float(np.sum(w * vals) / np.sum(w))
        else:
            moran_weighted = np.nan

    debug = None
    if return_debug:
        debug = {
            "N": int(N),
            "k": int(k),
            "n_clusters_total": int(K),
            "n_clusters_kept": int(len(per)),
            "n_clusters_skipped": int(len(skipped)),
            "min_count": int(min_count),
            "sym_graph": bool(sym_graph),
            "n_perms": int(n_perms),
            "size_weighted": bool(size_weighted),
            "cluster_sizes": sizes,          # 方便你直接看每个簇大小
        }

    if return_per_cluster and return_debug:
        return moran_weighted, moran_mean, per, debug
    if return_per_cluster:
        return moran_weighted, moran_mean, per
    if return_debug:
        return moran_weighted, moran_mean, debug
    return moran_weighted, moran_mean


# =========================
# Total metrics
# =========================
def compute_all_metrics(
    X: np.ndarray,
    labels: np.ndarray,
    coords: np.ndarray = None,
    # --- clustering quality on embedding
    silhouette_metric: str = "cosine",
    # --- Moran
    k_moran: int = 5,
    min_count_moran: int = 2,
    moran_sym: bool = True,
    moran_n_perms: int = 100,
    # --- CHAOS
    chaos_min_count: int = 2,
    # chaos_normalize: str = "used",
    chaos_normalize: str = "all",
    # --- LISI
    lisi_perplexity: int = 30,
    k_lisi_fallback: int = 30,
):
    X = np.asarray(X)
    labels = np.asarray(labels).reshape(-1)

    if X.shape[0] != labels.shape[0]:
        raise ValueError(f"X rows {X.shape[0]} != labels length {labels.shape[0]}.")

    if len(np.unique(labels)) < 2:
        raise ValueError("Silhouette/DB/CH require at least 2 clusters.")

    out = {
        "silhouette": float(silhouette_score(X, labels, metric=silhouette_metric)),
        "davies_bouldin": float(davies_bouldin_score(X, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(X, labels)),
    }

    if coords is not None:
        coords = np.asarray(coords, dtype=float)

        # --- Moran’s I (Squidpy, for clustered cell types)
        # moran_w, moran_mean, per, dbg = moran_cluster_spatial_squidpy(
        #     X=X,
        #     labels=labels,
        #     coords=coords,
        #     k=5,
        #     min_count=2,
        #     n_perms=100,
        #     sym_graph=True,
        #     size_weighted=True,
        #     return_per_cluster=True,
        #     return_debug=True,
        # )
        # print("moran_w, moran_mean =", moran_w, moran_mean)
        # print("debug =", dbg)
        # print("per_cluster keys =", list(per.keys())[:10], " ... total:", len(per))

        moran_w, moran_mean = moran_cluster_spatial_squidpy(
            X=X,
            labels=labels,
            coords=coords,
            k=k_moran,
            min_count=min_count_moran,
            n_perms=moran_n_perms,
            sym_graph=moran_sym,
            size_weighted=True,
        )
        out["morans_I_labels"] = float(moran_w)
        out["morans_I_labels_mean"] = float(moran_mean)

        # --- CHAOS
        out["CHAOS"] = float(
            chaos_score(labels, coords, min_count=chaos_min_count, normalize=chaos_normalize)
        )

        # --- LISI
        mean_lisi, _, mode_used = lisi_spatial_r_first(
            labels, coords, perplexity=lisi_perplexity, k_fallback=k_lisi_fallback
        )
        out["LISI"] = float(mean_lisi)
        out["LISI_mode"] = mode_used

    return out
