import os
import ot
import torch
import random
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import scanpy as sc
import scipy.sparse as sp
from torch.backends import cudnn
from scipy.sparse.csc import csc_matrix
from scipy.sparse.csr import csr_matrix
from scipy.sparse import issparse
from sklearn.neighbors import NearestNeighbors 
from sklearn.preprocessing import StandardScaler

# from .config import load_args
# args = load_args()

import numpy as np
import torch
from scipy import sparse

import anndata
import scipy
import sklearn
from typing import Optional



def build_edge_index_from_graph_neigh(adata):
    """
    将 adata.obsm['graph_neigh'] 中的邻接矩阵转换为 GAT 模型兼容的 edge_index。
    
    参数：
    adata：AnnData对象，要求存在 adata.obsm['graph_neigh']，其为邻接矩阵（可以是稀疏矩阵或numpy数组）。
    
    返回：
    edge_index：torch.LongTensor，形状为 [2, num_edges]，表示图的边索引。
    
    功能：
    1. 忽略邻接矩阵中的权重（将非零视为1），仅保留结构信息。
    2. 将邻接矩阵转换为COO格式，提取存在连边的 (i, j) 索引对。
    3. 为每条边自动添加反向边，使得边集表示无向图（双向边）。
    4. 转换结果为 LongTensor，并去除重复边和自环边，存入 adata.uns['edge_index_graph_neigh']。
    """
    # 确保存在'graph_neigh'邻接矩阵
    if 'graph_neigh' not in adata.obsm:
        raise KeyError("adata.obsm['graph_neigh'] 不存在，请确保已构建邻接矩阵。")
    adj = adata.obsm['graph_neigh']
    
    # 将邻接矩阵转换为COO格式以提取非零边索引
    if sparse.issparse(adj):
        # 稀疏矩阵情况下
        adj_coo = adj.tocoo()               # 转换为COO格式
        row_idx = adj_coo.row              # 源节点索引
        col_idx = adj_coo.col              # 目标节点索引
        # 若矩阵存储有权重，这里仅考虑非零结构，忽略权重
    else:
        # 普通numpy矩阵/数组情况下
        row_idx, col_idx = np.nonzero(adj)  # 获取所有非零项的索引对
    
    # 构建边索引对列表
    edges = np.vstack([row_idx, col_idx])   # 形状 [2, E]，每列一个边 (i->j)
    
    # 添加反向边 (j->i)，以确保图为无向双向
    reverse_edges = np.vstack([edges[1], edges[0]])
    all_edges = np.hstack([edges, reverse_edges])  # 合并正向和反向边
    
    # 去除自环边（如果有的话）以及重复边
    # 保留满足 i != j 的边
    mask = all_edges[0] != all_edges[1]
    all_edges = all_edges[:, mask]
    # 对列进行排序并去重
    # 转置为一列一行表示方便去重，再转回 [2, num_edges]
    all_edges = np.unique(all_edges, axis=1)
    
    # 将结果转换为torch的LongTensor类型 (shape [2, num_edges])
    edge_index_tensor = torch.LongTensor(all_edges)
    
    # 将结果保存到adata.uns，以备后续使用
    adata.uns['edge_index_graph_neigh'] = edge_index_tensor
    
    return edge_index_tensor


def build_edge_index_from_att_sample(adata, key='att_sample', bidirectional=True):
    """
    从注意力采样集构造 edge_index 并返回 torch.Tensor

    参数：
    - att_key: adata.obsm 中保存采样结果的键名
    - bidirectional: 是否构造双向边

    输出：
    - edge_index: [2, num_edges] 的 torch.LongTensor
    """
    att_sample = adata.obsm[key]  # shape: [N, top_k]
    row_indices = np.repeat(np.arange(att_sample.shape[0]), att_sample.shape[1])
    col_indices = att_sample.flatten()
    
    # 构造边 [i → j]
    edges = np.stack([row_indices, col_indices], axis=0)

    if bidirectional:
        # 加入反向边 [j → i]
        reverse_edges = np.stack([col_indices, row_indices], axis=0)
        edges = np.concatenate([edges, reverse_edges], axis=1)

    # 去重
    edges = np.unique(edges, axis=1)

    # 转为 tensor
    edge_index = torch.LongTensor(edges)

    return edge_index

########新版：全局topk局限在两跳空间邻域之内
import numpy as np
import torch
import torch.nn.functional as F

def construct_attention_samples_cosine(adata, A, alpha=0.5, top_k=4):
    """
    基于余弦相似度和邻接增强构造注意力样本集（两跳空间邻域内 top-k）。

    参数：
    - adata: AnnData 对象，要求 adata.obsm['feat'] 包含嵌入，形状 [N, d]
    - A: 邻接矩阵 (torch.Tensor 或 numpy.ndarray)，形状 [N, N]，
         一般传入的是 graph_neigh（kNN + I）
    - alpha: 邻居聚合系数
    - top_k: 每个节点保留的注意力样本个数
    输出：
    - 在 adata.obsm['att_sample'] 中保存一个 numpy 数组，形状 [N, top_k]，
      每行是该节点选出的 top-k 邻居索引（包含自身）
    """
    # if adata.uns["dataname"] in {"MouseBrain", "Human_lymph", "Human_Kidney", "E18_mouse_brain"}:   
    #     top_k = 6
    # else:
    #     top_k = 4

    X = adata.obsm['feat']

    # ---- 保证 A 是 tensor，并与 X 在同一设备 ----
    if not isinstance(A, torch.Tensor):
        A = torch.tensor(A, dtype=torch.float32)
    device = A.device

    if isinstance(X, np.ndarray):
        X = torch.tensor(X, dtype=torch.float32, device=device)
    else:
        X = X.to(device)

    N = X.size(0)

    # ---- 1) 特征 L2 归一化，计算全局余弦相似度 S ----
    X_norm = F.normalize(X, p=2, dim=1)          # [N, d]
    S = X_norm @ X_norm.T                        # [N, N]

    # ---- 2) 图增强：S <- S + alpha * (A @ S) ----
    if alpha != 0:
        S = S + alpha * (A @ S)

    # ---- 3) 构造两跳空间邻域 mask（基于 A） ----
    # 一跳邻接（包含自环）
    A1 = (A > 0).float()
    A1.fill_diagonal_(1.0)                       # 确保自己在一跳内

    # 两跳邻接：A2 = A1 @ A1
    A2 = A1 @ A1

    # 两跳邻域 mask：只要一跳或两跳连通就算候选
    # M[i, j] = 1 表示 j 在 i 的两跳邻域内（含自身）
    M = (A1 + A2 > 0).float()

    # ---- 4) 只在两跳邻域内做 top-k ----
    # 非两跳邻域的位置设为很小的值，避免被选中
    S_masked = S.masked_fill(M == 0, -1e9)

    # 确保自身一定被选中（对角线稍微调大一点即可）
    S_masked.fill_diagonal_(1e6)

    # 这里假设两跳邻域大小 >= top_k（在 kNN + 自环的图里通常成立）
    _, topk_indices = torch.topk(S_masked, k=top_k, dim=-1)

    # ---- 5) 写回 AnnData ----
    adata.obsm['att_sample'] = topk_indices.cpu().numpy()


def permutation(feature):
    # fix_seed(FLAGS.random_seed) 
    ids = np.arange(feature.shape[0])
    ids = np.random.permutation(ids)
    feature_permutated = feature[ids]
    
    return feature_permutated 


def construct_interaction(adata1, adata2, n_neighbors=4): 
    """Constructing spot-to-spot interactive graph"""
    # if adata1.uns["dataname"] in {"MouseBrain", "Human_lymph", "Human_Kidney", "E18_mouse_brain"}:   
    #     n_neighbors = 6
    # else:
    #     n_neighbors = 4
    #######################
    # n_neighbors=4
    # n_neighbors=6

    print(f"邻居数量：{n_neighbors}")

    position = adata1.obsm['spatial']
    
    # calculate distance matrix
    distance_matrix = ot.dist(position, position, metric='euclidean')
    n_spot = distance_matrix.shape[0]
    
    adata1.obsm['distance_matrix'] = distance_matrix
    adata2.obsm['distance_matrix'] = distance_matrix
    
    # find k-nearest neighbors
    interaction = np.zeros([n_spot, n_spot])  
    for i in range(n_spot):
        vec = distance_matrix[i, :]
        distance = vec.argsort()
        for t in range(1, n_neighbors + 1):
            y = distance[t]
            interaction[i, y] = 1
    
     
    adata1.obsm['graph_neigh'] = interaction
    adata2.obsm['graph_neigh'] = interaction
    
    #transform adj to symmetrical adj
    adj = interaction
    adj = adj + adj.T
    adj = np.where(adj>1, 1, adj)
    
    adata1.obsm['adj'] = adj
    adata2.obsm['adj'] = adj
    

    
# def preprocess(adata, device):
#     sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=3000)
#     sc.pp.normalize_total(adata, target_sum=1e4)
#     sc.pp.log1p(adata)
#     sc.pp.scale(adata, zero_center=False, max_value=10)


def get_feature(adata):
    """
    根据 adata.uns['modality'] 选择特征提取方式：
    - RNA: 使用 highly_variable 基因，从 X 中取出 feat，并做 permutation 增广
    - ATAC: 使用 adata.obsm['X_lsi'] 作为 feat，并做 permutation 增广
    结果存到：
        adata.obsm['feat'], adata.obsm['feat_a']
    """
    modality = adata.uns.get("modality", None)

    if modality == "RNA":
        # # 1) 只取高变基因
        # adata_Vars = adata[:, adata.var['highly_variable']]
        if "highly_variable" in adata.var.columns and adata.var["highly_variable"].sum() > 0:
            adata_Vars = adata[:, adata.var["highly_variable"]]
        else:
            # 没有高变基因就用全部基因
            adata_Vars = adata

        # 2) 稀疏矩阵转稠密
        if isinstance(adata_Vars.X, (csc_matrix, csr_matrix)):
            feat = adata_Vars.X.toarray()
        else:
            feat = adata_Vars.X

        pca = sklearn.decomposition.PCA(n_components=50)
        feat = pca.fit_transform(feat)

    elif modality == "ATAC":
        # 直接使用 LSI 结果
        if "X_lsi" not in adata.obsm:
            raise KeyError("ATAC 模态要求 adata.obsm['X_lsi'] 已经存在，请先运行 LSI 预处理。")
        feat = adata.obsm["X_lsi"]

    elif modality == "ADT":
        # CLR + scale 后，直接取 X
        X = adata.X
        if scipy.sparse.issparse(X):
            feat = X.toarray()
        else:
            feat = np.array(X)


    # data augmentation（两种模态都相同）
    feat_a = permutation(feat)

    # 存回 adata
    adata.obsm['feat'] = feat
    adata.obsm['feat_a'] = feat_a



def add_contrastive_label(adata1, adata2):
    # contrastive label
    n_spot = adata1.n_obs
    one_matrix = np.ones([n_spot, 1])
    zero_matrix = np.zeros([n_spot, 1])
    label_CSL = np.concatenate([one_matrix, zero_matrix], axis=1)
    adata1.obsm['label_CSL'] = label_CSL
    adata2.obsm['label_CSL'] = label_CSL

def fix_seed(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False
    
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8' 


def tfidf(X):

    # TF-IDF normalization
    idf = X.shape[0] / X.sum(axis=0)
    if scipy.sparse.issparse(X):
        tf = X.multiply(1 / X.sum(axis=1))
        return tf.multiply(idf)
    else:
        tf = X / X.sum(axis=1, keepdims=True)
        return tf * idf



def lsi(
        adata: anndata.AnnData,
        n_components: int = 50,
        use_highly_variable: Optional[bool] = False,  # peaks 不用 HVG
        **kwargs
    ) -> None:
    """
    LSI analysis for peak × spot matrices (Seurat v3 / Signac style)
    """
    print(f"Running LSI with {n_components} components (excluding the 1st PC).")

    # 1) 不使用 HVG（ATAC peaks 天然稀疏）
    adata_use = adata

    # 2) TF-IDF
    X_tfidf = tfidf(adata_use.X)

    # 3) SVD
    # X_tfidf = U Σ V^T
    # LSI embedding = U Σ
    U, S, VT = sklearn.utils.extmath.randomized_svd(
        X_tfidf,
        n_components=n_components,
        **kwargs
    )
    X_lsi = U * S

    # 4) 对 component（列）做标准化（axis=0）
    X_lsi -= X_lsi.mean(axis=0, keepdims=True)
    X_lsi /= X_lsi.std(axis=0, ddof=1, keepdims=True)

    # 5) 丢弃第一个成分（library size / depth）
    # 如果你希望得到 (n_components-1) 维特征，默认这样即可
    adata.obsm["X_lsi"] = X_lsi[:, 1:]

    print("LSI finished. Saved to adata.obsm['X_lsi']")



def clr_normalize_each_cell(adata, inplace=True):

    def seurat_clr(x):
        # TODO: support sparseness
        s = np.sum(np.log1p(x[x > 0]))
        exp = np.exp(s / len(x))
        return np.log1p(x / exp)

    if not inplace:
        adata = adata.copy()

    # apply to dense or sparse matrix, along axis. returns dense matrix
    # adata.X = np.apply_along_axis(
    #     seurat_clr, 1, (adata.X.A if scipy.sparse.issparse(adata.X) else np.array(adata.X))
    # )
    adata.X = np.apply_along_axis(
        seurat_clr, 1, (adata.X.toarray() if scipy.sparse.issparse(adata.X) else np.asarray(adata.X))
    )
    return adata


