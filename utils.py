import numpy as np
import pandas as pd
from sklearn import metrics
import scanpy as sc
import ot
from sklearn.decomposition import PCA

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
import warnings

import rpy2.robjects as ro
from rpy2.robjects import default_converter, numpy2ri
from rpy2.robjects.conversion import localconverter
from rpy2.robjects.packages import importr

mclust = importr("mclust")




def mclust_R(
    adata,
    num_cluster=None,
    modelNames="EEE",
    used_obsm="emb_pca",
    random_seed=2020,
):
    """
    使用 R 包 mclust 进行聚类。
    - 如果 num_cluster 为 None，则在 1~20 中自动搜索最佳簇数；
    - 否则使用指定的簇数。
    """
    import rpy2.robjects as robjects
    from rpy2.robjects import numpy2ri, default_converter
    from rpy2.robjects.conversion import localconverter

    r = robjects.r
    r("library(mclust)")
    r["set.seed"](random_seed)

    # 取出需要聚类的 embedding
    X = adata.obsm[used_obsm]
    X = np.asarray(X, dtype=float)  # 保证是 numpy array

    # 在 localconverter 作用域里启用 numpy <-> R 的自动转换
    with localconverter(default_converter + numpy2ri.converter):
        # 把数据和参数塞到 R 的环境里
        r.assign("X", X)
        if num_cluster is None:
            r.assign("G", robjects.IntVector(range(1, 21)))   # 自动搜索 1..20
        else:
            r.assign("G", robjects.IntVector([int(num_cluster)]))
        r.assign("modelNames", modelNames)

        # 直接在 R 里运行 Mclust，并提取所需字段
        r("res <- Mclust(X, G=G, modelNames=modelNames)")
        cls = np.asarray(r("res$classification"), dtype=int)
        k = int(np.asarray(r("res$G"))[0])

    # 写回到 adata
    adata.obs["mclust"] = cls
    adata.obs["mclust"] = adata.obs["mclust"].astype("int").astype("category")
    adata.uns["mclust_k"] = k

    if num_cluster is None:
        print(f"Mclust 自动选择的最优聚类数: {k}")

    return adata


def find_optimal_k(adata, k_range=range(2, 21), used_obsm='emb_pca', method='silhouette'):
    
    warnings.filterwarnings("ignore")  # 忽略警告以防报错中断
    scores = []

    for k in k_range:
        try:
            adata_temp = mclust_R(adata.copy(), num_cluster=k, used_obsm=used_obsm)
            labels = adata_temp.obs['mclust'].astype(int).values
            X = adata.obsm[used_obsm]
            if method == 'silhouette':
                score = silhouette_score(X, labels)
            elif method == 'dbi':
                score = -davies_bouldin_score(X, labels)  # 越小越好，取负值便于max选取
            else:
                raise ValueError(f"Unsupported method: {method}")
            scores.append(score)
        except Exception as e:
            print(f"Skipping k={k} due to error: {e}")
            scores.append(float('-inf'))  # 避免中断

    best_k = k_range[int(np.argmax(scores))]
    print(f"[AutoK] Best k by {method}: {best_k}")
    return best_k

# def find_optimal_k_bic_mclust(adata, used_obsm="emb_pca_rna", k_range=range(2, 15)):
#     X = np.asarray(adata.obsm[used_obsm], dtype=float)
#     n, p = X.shape

#     # R 的 matrix 默认按列填充；这里用 byrow=True 保证按行填充，等价于 python 的二维数组布局
#     rX = ro.r["matrix"](ro.FloatVector(X.ravel()), nrow=n, ncol=p, byrow=True)
#     G  = ro.IntVector(list(k_range))

#     fit = mclust.Mclust(rX, G=G)
#     fit.rx2("modelName")
#     return int(fit.rx2("G")[0])

def find_optimal_k_bic_mclust(adata, used_obsm="emb_pca", k_range=range(2, 15), verbose=True):
    X = np.asarray(adata.obsm[used_obsm], dtype=float)
    n, p = X.shape

    rX = ro.r["matrix"](ro.FloatVector(X.ravel()), nrow=n, ncol=p, byrow=True)
    G  = ro.IntVector(list(k_range))

    fit = mclust.Mclust(rX, G=G)

    best_k = int(fit.rx2("G")[0])
    model_name = str(fit.rx2("modelName")[0])  # 关键：取出并转成python字符串

    if verbose:
        print(f"[mclust] BIC-best k = {best_k}, modelName = {model_name}")

    return best_k, model_name


def clustering(adata, n_clusters=None, radius=50, key='emb_fused', method='mclust', start=0.1, end=3.0, increment=0.01, refinement=False):
    """\
    Spatial clustering based the learned representation.

    Parameters
    ----------
    adata : anndata
        AnnData object of scanpy package.
    n_clusters : int, optional
        The number of clusters. The default is 7.
    radius : int, optional
        The number of neighbors considered during refinement. The default is 50.
    key : string, optional
        The key of the learned representation in adata.obsm. The default is 'emb'.
    method : string, optional
        The tool for clustering. Supported tools include 'mclust', 'leiden', and 'louvain'. The default is 'mclust'. 
    start : float
        The start value for searching. The default is 0.1.
    end : float 
        The end value for searching. The default is 3.0.
    increment : float
        The step size to increase. The default is 0.01.   
    refinement : bool, optional
        Refine the predicted labels or not. The default is False.

    Returns
    -------
    None.

    """
    
    pca = PCA(n_components=20, random_state=42) 
    embedding = pca.fit_transform(adata.obsm[key].copy())
    # embedding_n = embedding / (np.linalg.norm(embedding, axis=1, keepdims=True) + 1e-12)
    # embedding = adata.obsm[key]
    adata.obsm['emb_pca'] = embedding

    

    # ######直接图像特征聚类
    # pca = PCA(n_components=20, random_state=42) 
    # embedding = pca.fit_transform(adata.obsm['image_feat'].copy())
    # adata.obsm['emb_pca'] = embedding
    if method == 'mclust':
        if n_clusters is None:
            best_k = find_optimal_k_bic_mclust(adata, k_range=range(4, 15), used_obsm='emb_pca',verbose=True)
            adata = mclust_R(adata, used_obsm='emb_pca', num_cluster=best_k)
            adata.uns['optimal_k'] = best_k
        else:
            adata = mclust_R(adata, used_obsm='emb_pca', num_cluster=n_clusters)
        adata.obs['domain'] = adata.obs['mclust']

    # if method == 'mclust':
    #     if n_clusters is None:
    #         # 自动搜索最佳聚类数（推荐设定一个范围）
    #         best_k = find_optimal_k(adata, k_range=range(4, 15), used_obsm='emb_pca', method='silhouette')
    #         adata = mclust_R(adata, used_obsm='emb_pca', num_cluster=best_k)
    #         adata.uns['optimal_k'] = best_k
    #     else:
    #         adata = mclust_R(adata, used_obsm='emb_pca', num_cluster=n_clusters)
    #     adata.obs['domain'] = adata.obs['mclust']

    elif method == 'leiden':
        res = search_res(adata, n_clusters, use_rep='emb_pca', method=method, start=start, end=end, increment=increment)
        sc.tl.leiden(adata, random_state=0, resolution=res)
        adata.obs['domain'] = adata.obs['leiden']
    elif method == 'louvain':
        res = search_res(adata, n_clusters, use_rep='emb_pca', method=method, start=start, end=end, increment=increment)
        sc.tl.louvain(adata, random_state=0, resolution=res)
        adata.obs['domain'] = adata.obs['louvain'] 
       
    if refinement:  
        new_type = refine_label(adata, radius, key='domain')
        adata.obs['domain'] = new_type 

def clustering_rna(adata, n_clusters=None, radius=50, key='emb', method='mclust', start=0.1, end=3.0, increment=0.01, refinement=False):
    pca = PCA(n_components=20, random_state=42) 
    embedding = pca.fit_transform(adata.obsm[key].copy())
    # embedding = adata.obsm[key]
    adata.obsm['emb_pca_rna'] = embedding

    # ######直接图像特征聚类
    # pca = PCA(n_components=20, random_state=42) 
    # embedding = pca.fit_transform(adata.obsm['image_feat'].copy())
    # adata.obsm['emb_pca'] = embedding
    if method == 'mclust':
        if n_clusters is None:
            best_k = find_optimal_k_bic_mclust(adata, k_range=range(4, 15), used_obsm='emb_pca_rna')
            adata = mclust_R(adata, used_obsm='emb_pca_rna', num_cluster=best_k)
            adata.uns['optimal_k'] = best_k
        else:
            adata = mclust_R(adata, used_obsm='emb_pca_rna', num_cluster=n_clusters)
        adata.obs['domain_rna'] = adata.obs['mclust']

    elif method == 'leiden':
        res = search_res(adata, n_clusters, use_rep='emb_pca', method=method, start=start, end=end, increment=increment)
        sc.tl.leiden(adata, random_state=0, resolution=res)
        adata.obs['domain'] = adata.obs['leiden']
    elif method == 'louvain':
        res = search_res(adata, n_clusters, use_rep='emb_pca', method=method, start=start, end=end, increment=increment)
        sc.tl.louvain(adata, random_state=0, resolution=res)
        adata.obs['domain'] = adata.obs['louvain'] 
       
    if refinement:  
        new_type = refine_label(adata, radius, key='domain')
        adata.obs['domain'] = new_type 

       
def refine_label(adata, radius=50, key='label'):
    n_neigh = radius
    new_type = []
    old_type = adata.obs[key].values
    
    #calculate distance
    position = adata.obsm['spatial']
    distance = ot.dist(position, position, metric='euclidean')
           
    n_cell = distance.shape[0]
    
    for i in range(n_cell):
        vec  = distance[i, :]
        index = vec.argsort()
        neigh_type = []
        for j in range(1, n_neigh+1):
            neigh_type.append(old_type[index[j]])
        max_type = max(neigh_type, key=neigh_type.count)
        new_type.append(max_type)
        
    new_type = [str(i) for i in list(new_type)]    
    #adata.obs['label_refined'] = np.array(new_type)
    
    return new_type

    
def search_res(adata, n_clusters, method='leiden', use_rep='emb', start=0.1, end=3.0, increment=0.01):
    '''\
    Searching corresponding resolution according to given cluster number
    
    Parameters
    ----------
    adata : anndata
        AnnData object of spatial data.
    n_clusters : int
        Targetting number of clusters.
    method : string
        Tool for clustering. Supported tools include 'leiden' and 'louvain'. The default is 'leiden'.    
    use_rep : string
        The indicated representation for clustering.
    start : float
        The start value for searching.
    end : float 
        The end value for searching.
    increment : float
        The step size to increase.
        
    Returns
    -------
    res : float
        Resolution.
        
    '''
    print('Searching resolution...')
    label = 0
    sc.pp.neighbors(adata, n_neighbors=50, use_rep=use_rep)
    for res in sorted(list(np.arange(start, end, increment)), reverse=True):
        if method == 'leiden':
           sc.tl.leiden(adata, random_state=0, resolution=res)
           count_unique = len(pd.DataFrame(adata.obs['leiden']).leiden.unique())
           print('resolution={}, cluster number={}'.format(res, count_unique))
        elif method == 'louvain':
           sc.tl.louvain(adata, random_state=0, resolution=res)
           count_unique = len(pd.DataFrame(adata.obs['louvain']).louvain.unique()) 
           print('resolution={}, cluster number={}'.format(res, count_unique))
        if count_unique == n_clusters:
            label = 1
            break

    assert label==1, "Resolution is not found. Please try bigger range or smaller step!." 
       
    return res    

