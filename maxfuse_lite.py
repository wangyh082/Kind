############################################ 可导版
import torch
import torch.nn.functional as F
import numpy as np
import torch.nn as nn
from typing import Tuple

class FusionAttn(nn.Module):
    """SpaMI-style modality attention fusion (node-wise gating).

    Given z1,z2 in R^{Nxd}, output:
        alpha in R^{N x 2}, softmax-normalized per node
        z_fuse in R^{N x d}
    """

    def __init__(self, d: int = 64, hidden: int = 64):
        super().__init__()
        self.fc_v = nn.Linear(2 * d, hidden)
        self.fc_u = nn.Linear(hidden, 2)

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if z1.shape != z2.shape:
            raise ValueError(f"z1 and z2 must have the same shape, got {z1.shape} vs {z2.shape}")
        zc = torch.cat([z1, z2], dim=1)  # [N,2d]
        v = torch.tanh(self.fc_v(zc))    # [N,hidden]
        u = self.fc_u(v)                 # [N,2]
        alpha = F.softmax(u, dim=1)
        z_fuse = alpha[:, 0:1] * z1 + alpha[:, 1:2] * z2
        return z_fuse, alpha

'''
def fuse_by_adaptive_weight_torch(
    H_y_cc: torch.Tensor,
    H_z_cc: torch.Tensor,
    adj: torch.Tensor,
    temp: float = 1.0,
    eps: float = 1e-8,
    normalize: bool = True,
):
    """
    H_y_cc, H_z_cc: [N, d]  (已经在同一个 CCA 子空间)
    adj: [N, N] torch.Tensor 或 torch sparse tensor (不需要梯度)
    temp: softmax 温度，越大越接近均匀权重（更像 0.5/0.5）
    normalize: 是否先对 H_y_cc/H_z_cc 做 LayerNorm，防止尺度差影响权重

    return:
        E_raw: [N, d]
        alpha_yz: [N, 2] (每个样本对 y/z 的权重，和为1)
    """
    assert H_y_cc.shape == H_z_cc.shape, "H_y_cc and H_z_cc must have same shape"
    N, d = H_y_cc.shape

    # 保证在同 device
    device = H_y_cc.device
    if not torch.is_tensor(adj):
        raise TypeError("adj must be a torch.Tensor (dense or sparse)")
    adj = adj.to(device)

    # 可选：先做归一化，避免“哪路数值大就被当成更可信”
    if normalize:
        H_y_cc_n = F.layer_norm(H_y_cc, (d,))
        H_z_cc_n = F.layer_norm(H_z_cc, (d,))
    else:
        H_y_cc_n, H_z_cc_n = H_y_cc, H_z_cc

    # 构造 A_hat = D^{-1} A 并实现 A_hat @ E
    if adj.is_sparse:
        deg = torch.sparse.sum(adj, dim=1).to_dense().clamp_min(eps)  # [N]
        inv_deg = 1.0 / deg

        def Ahat_mul(E):
            AE = torch.sparse.mm(adj, E)                # [N, d]
            return AE * inv_deg.unsqueeze(1)            # 行归一化
    else:
        deg = adj.sum(dim=1).clamp_min(eps)             # [N]
        Ahat = adj / deg.unsqueeze(1)

        def Ahat_mul(E):
            return Ahat @ E

    # 平滑残差：r(i) = mean_j (E_i - (AhatE)_i)^2
    def residual(E):
        diff = E - Ahat_mul(E)
        return (diff * diff).mean(dim=1)                # [N]

    ry = residual(H_y_cc_n)
    rz = residual(H_z_cc_n)

    logits = torch.stack([-ry, -rz], dim=1)             # [N,2]
    alpha_yz = F.softmax(logits / max(temp, eps), dim=1)

    E_raw = alpha_yz[:, [0]] * H_y_cc + alpha_yz[:, [1]] * H_z_cc
    return E_raw, alpha_yz
'''


def run_cca_torch(H_y: torch.Tensor,
                  H_z: torch.Tensor,
                  cca_dim: int = 32,
                  reg: float = 1e-3):
    """
    H_y, H_z: [N, d_y] / [N, d_z] 的 torch.Tensor，在同一个 device 上（最好是 GPU）
    返回:
        H_y_cc, H_z_cc: [N, cca_dim] 的 CCA 表征
    这个实现是可导的，梯度会从 H_y_cc/H_z_cc 传回 H_y/H_z。
    """
    device = H_y.device
    N = H_y.shape[0]

    # 1. 去中心化
    H_yc = H_y - H_y.mean(dim=0, keepdim=True)
    H_zc = H_z - H_z.mean(dim=0, keepdim=True)

    d_y = H_yc.shape[1]
    d_z = H_zc.shape[1]

    # 2. 协方差矩阵 C_yy, C_zz, C_yz
    C_yy = (H_yc.T @ H_yc) / (N - 1.0) + reg * torch.eye(d_y, device=device)
    C_zz = (H_zc.T @ H_zc) / (N - 1.0) + reg * torch.eye(d_z, device=device)
    C_yz = (H_yc.T @ H_zc) / (N - 1.0)

    # 数值上强制对称一下（eigh 更稳）  消除GPU 浮点累积误差
    C_yy = 0.5 * (C_yy + C_yy.T)
    C_zz = 0.5 * (C_zz + C_zz.T)

    #############什么是白化？####################
    # 先把椭圆转正（旋转到主轴方向）
    # 再把长轴压短、短轴拉长（让两个方向方差都变成 1）
    # 最终点云变成一个圆（各方向方差相同，且维度之间不再相关）
    ############################################################

    # 3. whiten：C^{-1/2}       先把“每个模态内部的尺度、相关性、倾斜程度”都清掉，再公平地比较 y 和 z 之间真正的对应关系。
    eps = 1e-7
    eigvals_y, eigvecs_y = torch.linalg.eigh(C_yy)   # SPD → 可导
    eigvals_z, eigvecs_z = torch.linalg.eigh(C_zz)   ##沿这些方向的方差大小（拉伸/压缩需要它）  +   椭圆主轴的方向（转正需要它）

    inv_sqrt_y = eigvecs_y @ torch.diag(torch.clamp(eigvals_y, min=eps).rsqrt()) @ eigvecs_y.T   ##把坐标旋转到主轴坐标系（椭圆转正），对每条主轴分别缩放（捏成圆），再旋回原来的坐标系（保持在原坐标系表达）
    inv_sqrt_z = eigvecs_z @ torch.diag(torch.clamp(eigvals_z, min=eps).rsqrt()) @ eigvecs_z.T   ##C−1/2 = V * Λ−1/2 * V⊤


    ##############################################################
    # M：白化后的跨模态关系矩阵（谁对应谁）
    # U/V：这张关系矩阵里“最强的对应方向对”
    # S：每一对方向对应得有多强（强度排序）
    # 用 U[:,:k] 和 V[:,:k]（前 k=cca_dim 对）构造投影 W_y,W_z
    ##############################################################

    # 4. 中间矩阵 M = C_yy^{-1/2} C_yz C_zz^{-1/2}
    # 左边乘 Cyy−1/2：把 y 变成“圆形标准空间”
    # 右边乘 Czz−1/2：把 z 也变成“圆形标准空间”
    # 中间 Cyz：描述 y 和 z 的关联所以M就是在“公平尺度”下的真实关联矩阵
    # 然后对 M 做 SVD，找最强对应方向。
    M = inv_sqrt_y @ C_yz @ inv_sqrt_z  # [d_y, d_z]   M表示两个空间之间的关系

    # 5. 对 M 做 SVD，取前 cca_dim 个 canonical components
    # S（奇异值）越大：表示这对方向“对应得越强”（越相关）
    # U[:,0] 与 V[:,0] 就是 最强对应的一对方向
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)  # 支持反向传播  
    V = Vh.T  # [d_z, r]

    cca_dim = min(cca_dim, U.shape[1], V.shape[1])
    #U, V 是在白化空间里找到的方向，再乘回 inv_sqrt_*，把方向映射回原来的 y/z 空间
    W_y = inv_sqrt_y @ U[:, :cca_dim]  # [d_y, cca_dim]
    W_z = inv_sqrt_z @ V[:, :cca_dim]  # [d_z, cca_dim]

    # 6. 投影得到 CCA 子空间表示
    H_y_cc = H_yc @ W_y  # [N, cca_dim]
    H_z_cc = H_zc @ W_z  # [N, cca_dim]

    # 7. 标准化（center + scale），保持和你原来逻辑一致
    H_y_cc = (H_y_cc - H_y_cc.mean(dim=0, keepdim=True)) / (H_y_cc.std(dim=0, keepdim=True) + 1e-8)
    H_z_cc = (H_z_cc - H_z_cc.mean(dim=0, keepdim=True)) / (H_z_cc.std(dim=0, keepdim=True) + 1e-8)

    return H_y_cc, H_z_cc


def fuse_by_mean_torch(H_y_cc: torch.Tensor, H_z_cc: torch.Tensor):
    # return 0.2 * H_y_cc + 0.8 * H_z_cc    #####Mouse_embryo
    return 0.5 * H_y_cc + 0.5 * H_z_cc
    # return 0.1 * H_y_cc + 0.9 * H_z_cc      ######E18
    # return 0.8 * H_y_cc + 0.2 * H_z_cc      ######Human_tonsil


def fuzzy_smoothing_torch(E_raw: torch.Tensor,
                          A: torch.Tensor,
                          w: float = 0.6):
    """
    E_raw: [N, d] joint embedding
    A: [N, N] 邻接矩阵 (0/1 或权重)，torch.Tensor，不需要梯度
    """
    A = A.to(E_raw.device)

    deg = A.sum(dim=1)  # [N]
    deg = torch.clamp(deg, min=1.0)
    D_inv = 1.0 / deg   # [N]

    # 邻域平均：D^{-1} A E
    E_neigh = (A @ E_raw) * D_inv[:, None]

    E_smooth = w * E_raw + (1.0 - w) * E_neigh
    return E_smooth


def CCAFS_torch(H_y,
                H_z,
                adj,
                cca_dim=32,
                w=0.6):
    """
    纯 torch + 可导版：
    - H_y, H_z: torch.Tensor，来自 encoder（例如 h1, h2），必须带梯度
    - adj: torch.Tensor (N, N)，空间邻接矩阵，不需要梯度
    """
    # ---- 1. 统一成 torch.Tensor（注意不要打断梯度） ----
    if isinstance(H_y, np.ndarray):
        H_y_t = torch.from_numpy(H_y).float()
    elif isinstance(H_y, torch.Tensor):
        H_y_t = H_y
    else:
        raise TypeError("H_y must be torch.Tensor or np.ndarray")

    if isinstance(H_z, np.ndarray):
        H_z_t = torch.from_numpy(H_z).float()
    elif isinstance(H_z, torch.Tensor):
        H_z_t = H_z
    else:
        raise TypeError("H_z must be torch.Tensor or np.ndarray")

    if isinstance(adj, np.ndarray):
        adj_t = torch.from_numpy(adj).float()
    elif isinstance(adj, torch.Tensor):
        adj_t = adj
    else:
        raise TypeError("adj must be torch.Tensor or np.ndarray")

    # 选一个统一的 device
    device = H_y_t.device
    H_z_t = H_z_t.to(device)
    adj_t = adj_t.to(device)

    # ---- 2. CCA → 平均 → fuzzy smoothing（全部带梯度） ----
    H_y_cc, H_z_cc = run_cca_torch(H_y_t, H_z_t, cca_dim=cca_dim)  # 可导


    ###############平均融合
    E_raw = fuse_by_mean_torch(H_y_cc, H_z_cc)                     # 可导
    # E_raw, alpha_yz = fuse_by_adaptive_weight_torch(H_y_cc, H_z_cc, adj=adj_t, temp=1.0)

    ##############删除邻域平滑
    E_joint = E_raw
    E_joint = fuzzy_smoothing_torch(E_raw, adj_t, w=w)             # 可导
    E_1 = fuzzy_smoothing_torch(H_y_cc, adj_t, w=w)  
    E_2 = fuzzy_smoothing_torch(H_z_cc, adj_t, w=w)  
    return E_joint, E_1, E_2

