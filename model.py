import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module
import numpy as np
import math
# from .config import load_args
# args = load_args()

from GAT import GATConv

class AttentionPool(nn.Module):
    # def __init__(self, in_dim, out_dim=64, num_heads=args.nhead, dropout=args.dropout):
    def __init__(self, in_dim, out_dim=64, num_heads=2, dropout=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = out_dim // num_heads

        self.Q = nn.Linear(in_dim, out_dim)
        self.K = nn.Linear(in_dim, out_dim)
        self.V = nn.Linear(in_dim, out_dim)

        self.spatial_proj = nn.Linear(2, num_heads)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, emb, sample_indices, coord=None):
        
        N, D = emb.shape
        H, d = self.num_heads, self.head_dim
        k = sample_indices.size(1)

        Q = self.Q(emb).view(N, H, d)  # [N, H, d]
        K_all = self.K(emb).view(N, H, d)
        V_all = self.V(emb).view(N, H, d)

        # gather K, V: [N, k, H, d]
        K = torch.gather(K_all[None].expand(N, -1, -1, -1), 1, sample_indices.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, H, d))
        V = torch.gather(V_all[None].expand(N, -1, -1, -1), 1, sample_indices.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, H, d))

        # 计算注意力得分 [N, H, k]
        # attn_logits = (Q.unsqueeze(2) * K).sum(-1) / math.sqrt(d)
        attn_logits = (Q.unsqueeze(1) * K).sum(-1).permute(0, 2, 1) / math.sqrt(d)


        if coord is not None:
            center_coord = coord.unsqueeze(1)  # [N, 1, 2]
            neigh_coord = coord[sample_indices]  # [N, k, 2]
            spatial_bias = self.spatial_proj(center_coord - neigh_coord).permute(2, 0, 1)  # [H, N, k]
            attn_logits = attn_logits + spatial_bias.permute(1, 0, 2)  # [N, H, k]


        attn_weights = F.softmax(attn_logits, dim=-1)  # [N, H, k]
        attn_weights = self.dropout(attn_weights)

        # 聚合 [N, H, d]
        output = torch.einsum("nhk, nkhd -> nhd", attn_weights, V)

        output = output.contiguous().view(N, -1)  # [N, D]
        return F.normalize(self.norm(output), p=2, dim=1)


class Discriminator(nn.Module):
    def __init__(self, n_h):
        super(Discriminator, self).__init__()
        self.f_k = nn.Bilinear(n_h, n_h, 1)

        for m in self.modules():
            self.weights_init(m)

    def weights_init(self, m):
        if isinstance(m, nn.Bilinear):
            torch.nn.init.xavier_uniform_(m.weight.data)
            if m.bias is not None:
                m.bias.data.fill_(0.0)

    def forward(self, c, h_pl, h_mi, s_bias1=None, s_bias2=None):
        c_x = c.expand_as(h_pl)  

        sc_1 = self.f_k(h_pl, c_x)
        sc_2 = self.f_k(h_mi, c_x)

        if s_bias1 is not None:
            sc_1 += s_bias1
        if s_bias2 is not None:
            sc_2 += s_bias2

        logits = torch.cat((sc_1, sc_2), 1)

        return logits
    

class AvgReadoutWithSamples(nn.Module):
    def __init__(self):
        super(AvgReadoutWithSamples, self).__init__()

    def forward(self, emb, sample_indices):
        """
        emb: [N, D] 节点嵌入特征
        sample_indices: [N, k] 每个节点的注意力样本索引
        """
        sample_emb = emb[sample_indices]  # [N, k, D]
        avg_emb = sample_emb.mean(dim=1)  # [N, D]
        return F.normalize(avg_emb, p=2, dim=1)
    
class AvgReadout(nn.Module):
    def __init__(self):
        super(AvgReadout, self).__init__()

    def forward(self, emb, mask=None):
        vsum = torch.mm(mask, emb)
        row_sum = torch.sum(mask, 1)
        row_sum = row_sum.expand((vsum.shape[1], row_sum.shape[0])).T
        global_emb = vsum / row_sum 
          
        return F.normalize(global_emb, p=2, dim=1) 


class Encoder(Module):
    # def __init__(self, in_features, out_features, graph_neigh,sample_indices, coord, dropout=args.dropout, act=args.act):
    def __init__(self, in_features, out_features, graph_neigh, sample_indices, coord, dropout=0.0, act='elu'):
        super(Encoder, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.graph_neigh = graph_neigh
        self.sample_indices = sample_indices
        self.coord = coord
        self.dropout = dropout
        self.act = act      
        
        self.disc = Discriminator(self.out_features)
        self.sigm = nn.Sigmoid()

        self.read = AttentionPool(
            in_dim=out_features,
            out_dim=out_features,
            num_heads=4,
        )

        # self.read = AvgReadout()
        
        in_dim = self.in_features 
        num_hidden = 128
        out_dim = self.out_features

        self.conv1 = GATConv(in_dim, num_hidden, heads=4, concat=False,dropout=self.dropout, add_self_loops=False, bias=False)#初始化encoder的第一个GAT层
        self.conv2 = GATConv(num_hidden, out_dim, heads=2, concat=False,dropout=self.dropout, add_self_loops=False, bias=False)#初始化encoder的第二个GAT层
        self.decoder = buildNetwork([self.out_features]+[num_hidden], input_dim=self.in_features,activation=self.act, dropout=self.dropout)
        

    def forward(self, feat, feat_a, edge_index):
        h1 = F.elu(self.conv1(feat, edge_index))
        h2 = self.conv2(h1, edge_index, attention=False)
        h3 = self.decoder(h2)
        
        h1_a = F.elu(self.conv1(feat_a, edge_index))
        h2_a = self.conv2(h1_a, edge_index, attention=False)
        h3_a =self.decoder(h2_a)

        g = self.read(h2, self.sample_indices, self.coord)
        # g = self.read(h2, self.graph_neigh) 
        g = self.sigm(g)

        g_a = self.read(h2_a, self.sample_indices, self.coord)
        # g_a = self.read(h2_a, self.graph_neigh) 
        g_a = self.sigm(g_a)

        ret = self.disc(g, h2, h2_a)
        ret_a = self.disc(g_a, h2_a, h2)

        return h2, h3 , ret, ret_a


def buildNetwork(layers, input_dim,activation="relu", dropout=0.0):
    net = []  
    for i in range(1, len(layers)):
        net.append(nn.Linear(layers[i-1], layers[i]))
        net.append(nn.BatchNorm1d(layers[i]))
        if activation=="relu":
            net.append(nn.ReLU())
        elif activation=="sigmoid":
            net.append(nn.Sigmoid())
        elif activation=="elu":
            net.append(nn.ELU())
        elif activation=="lrelu":
            net.append(nn.LeakyReLU(negative_slope=0.2))
        if dropout > 0:
            net.append(nn.Dropout(p=dropout))
        net.append(nn.Linear(layers[-1],input_dim))
    return nn.Sequential(*net)    





############CCR_Loss##############
def _off_diagonal(x: torch.Tensor) -> torch.Tensor:
    """
    返回矩阵 x 的所有非对角元素，展平为一维向量。
    假定 x 为方阵 [N, N]。
    """
    n, m = x.shape
    assert n == m, "correlation matrix must be square"
    # 一个常用的小 trick：去掉对角线
    return x.reshape(-1)[:-1].reshape(n - 1, n + 1)[:, 1:].reshape(-1)


def Kernel_identity_aligament_loss(z1, z2, sigma=1.0, eps=1e-8):
    # 可选：先标准化/归一化，避免尺度爆炸
    z1 = F.normalize(z1, dim=1, eps=eps)
    z2 = F.normalize(z2, dim=1, eps=eps)

    # pairwise squared distance: [N,N]
    # ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a·b
    a2 = (z1**2).sum(dim=1, keepdim=True)          # [N,1]
    b2 = (z2**2).sum(dim=1, keepdim=True).t()      # [1,N]
    dist2 = a2 + b2 - 2.0 * (z1 @ z2.t())          # [N,N]

    S = torch.exp(-dist2 / (2.0 * sigma**2))       # (0,1]

    diag = torch.diagonal(S)
    off  = _off_diagonal(S)
    return (diag - 1).pow(2).mean() + off.pow(2).mean()


############CCR_Loss##############
    