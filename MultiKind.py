import torch
from preprocess import construct_interaction, add_contrastive_label, permutation, fix_seed,get_feature,construct_attention_samples_cosine, build_edge_index_from_att_sample
from maxfuse_lite import CCAFS_torch
import numpy as np

from model import Encoder,buildNetwork,Kernel_identity_aligament_loss
from tqdm import tqdm
from torch import nn
import torch.nn.functional as F
import pandas as pd

# from .config import load_args


class run():
    def __init__(self, 
        adata1,
        adata2,
        device= torch.device('cpu'),
        learning_rate=0.001,
        weight_decay=0.00,
        epochs=600, 
        dim_input=3000,
        dim_output=64,
        random_seed = 42,
        alpha = 10.0,
        beta = 1.0,
        n_clusters = None
        ):
        
        self.adata1 = adata1.copy()
        self.adata2 = adata2.copy()
        self.device = device
        self.learning_rate=learning_rate
        self.weight_decay=weight_decay
        self.epochs=epochs
        self.random_seed = random_seed
        self.alpha = alpha
        self.beta = beta
        self.n_clusters = n_clusters

        self.cca_dim = 32

        fix_seed(self.random_seed)

        #### adj
        print("adj ing......")
        construct_interaction(self.adata1, self.adata2)
        print("complete adj")
        
        ###### label_CSL
        print("label_CSL ing......")
        add_contrastive_label(self.adata1, self.adata2)    
        print("complete label_CSL")
        
        ####### feat
        print("feat ing......")
        get_feature(self.adata1)
        get_feature(self.adata2)
        print("complete feat")

        # self.adj = self.adata1.obsm['adj']
        self.adj = torch.FloatTensor(self.adata1.obsm['adj'].copy()).to(self.device)
        self.graph_neigh = torch.FloatTensor(self.adata1.obsm['graph_neigh'].copy() + np.eye(self.adj.shape[0])).to(self.device)

        ######### 计算注意力样本集
        print("att_sample ing......")
        construct_attention_samples_cosine(self.adata1, A = self.graph_neigh)
        construct_attention_samples_cosine(self.adata2, A = self.graph_neigh)
        print("att_sample feat")


        print("edge_index ing......")
        edge_index_1 = build_edge_index_from_att_sample(self.adata1, bidirectional=True)
        self.adata1.uns['edge_index'] = edge_index_1.cpu().numpy()  # 注意保存为 numpy 格式
        edge_index_2 = build_edge_index_from_att_sample(self.adata2, bidirectional=True)
        self.adata2.uns['edge_index'] = edge_index_2.cpu().numpy()  # 注意保存为 numpy 格式
        print("edge_index feat")

        print("Pre-processing complete!")

        self.adata1_features = torch.FloatTensor(self.adata1.obsm['feat'].copy()).to(self.device)
        self.adata1_features_a = torch.FloatTensor(self.adata1.obsm['feat_a'].copy()).to(self.device)
        self.adata1_label_CSL = torch.FloatTensor(self.adata1.obsm['label_CSL']).to(self.device)
        self.adata1_coord = torch.FloatTensor(self.adata1.obsm['spatial'].copy()).to(self.device)
        self.adata1_topk_indices = torch.LongTensor(self.adata1.obsm['att_sample'].copy()).to(self.device)
        self.adata1_edge_index = torch.LongTensor(self.adata1.uns['edge_index'].copy()).to(self.device)
        self.adata1_dim_input = self.adata1_features.shape[1]  # 加图像后为3050维
        self.adata1_dim_output = dim_output    # 64维
        
        self.adata2_features = torch.FloatTensor(self.adata2.obsm['feat'].copy()).to(self.device)
        self.adata2_features_a = torch.FloatTensor(self.adata2.obsm['feat_a'].copy()).to(self.device)
        self.adata2_label_CSL = torch.FloatTensor(self.adata2.obsm['label_CSL']).to(self.device)
        self.adata2_coord = torch.FloatTensor(self.adata2.obsm['spatial'].copy()).to(self.device)
        self.adata2_topk_indices = torch.LongTensor(self.adata2.obsm['att_sample'].copy()).to(self.device)
        self.adata2_edge_index = torch.LongTensor(self.adata2.uns['edge_index'].copy()).to(self.device)
        self.adata2_dim_input = self.adata2_features.shape[1]  # 加图像后为3050维
        self.adata2_dim_output = dim_output    # 64维
    
    


    def train(self):
        # ====== 1) 定义两个编码器 ======
        self.model1 = Encoder(
            self.adata1_dim_input, self.adata1_dim_output,
            self.graph_neigh, self.adata1_topk_indices, self.adata1_coord
        ).to(self.device)

        self.model2 = Encoder(
            self.adata2_dim_input, self.adata1_dim_output,
            self.graph_neigh, self.adata2_topk_indices, self.adata2_coord
        ).to(self.device)

        # CSL 损失可以共用一个 BCEWithLogitsLoss
        self.loss_CSL = nn.BCEWithLogitsLoss()

        self.z_fused_dim = self.cca_dim   #计算维度
        rna_num_hidden = 128
        atac_num_hidden = 128
        self.decoder_1 = buildNetwork([self.z_fused_dim]+[rna_num_hidden], input_dim=self.adata1_dim_input,activation="elu", dropout=0.0).to(self.device)
        self.decoder_2 = buildNetwork([self.z_fused_dim]+[atac_num_hidden], input_dim=self.adata2_dim_input,activation="elu", dropout=0.0).to(self.device)
        
        # ====== 2) 一个共同的 optimizer，参数 = model1 + model2 ======
        params = list(self.model1.parameters()) + list(self.model2.parameters()) + list(self.decoder_1.parameters()) + list(self.decoder_2.parameters())

        self.optimizer = torch.optim.Adam(
            params,
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )

        print('Begin to train ST data...')
        self.model1.train()
        self.model2.train()

        ###################################### D matrix heapmap#################
        # ===== 保存 before KIA 的 embedding，用于后续画 D matrix =====
        self.model1.eval()
        self.model2.eval()

        with torch.no_grad():
            h1_before, _, _, _ = self.model1(
                self.adata1_features, self.adata1_features_a, self.adata1_edge_index
            )
            h2_before, _, _, _ = self.model2(
                self.adata2_features, self.adata2_features_a, self.adata2_edge_index
            )

        # 抽样，避免 D matrix 太大
        N = h1_before.shape[0]
        n_show = min(500, N)
        np.random.seed(self.random_seed)
        idx_D = np.random.choice(N, n_show, replace=False)

        # 如果有 domain，可以按 domain 排序，让热图更清楚；没有就保持随机顺序
        if "domain" in self.adata1.obs.columns:
            domain_D = self.adata1.obs["domain"].astype(str).values
            idx_D = idx_D[np.argsort(domain_D[idx_D])]

        h1_before_D = h1_before[idx_D].detach().cpu().numpy().astype(np.float32)
        h2_before_D = h2_before[idx_D].detach().cpu().numpy().astype(np.float32)

        self.model1.train()
        self.model2.train()
        ###################################### D matrix heapmap#################

        
        ########################
        # 保存各个loss
        self.history = {
            "total_loss": [],
            "loss_1": [],
            "loss_2": [],
            "loss_ccr": [],
            "loss1_rec": [],
            "loss1_sl": [],
            "loss2_rec": [],
            "loss2_sl": [],
            "loss_rna": [],
            "loss_atac": [],
        }

        for epoch in tqdm(range(self.epochs)):
            self.model1.train()
            self.model2.train()

            # data augmentation（随机重排特征）
            self.adata1_features_a = permutation(self.adata1_features)
            self.adata2_features_a = permutation(self.adata2_features)

            # ---------- 前向：模态 1 ----------
            h1, z1, ret1, ret1_a = self.model1(    ###隐藏层，重建层
                self.adata1_features, self.adata1_features_a, self.adata1_edge_index
            )
            loss1_sl_1 = self.loss_CSL(ret1,   self.adata1_label_CSL)
            loss1_sl_2 = self.loss_CSL(ret1_a, self.adata1_label_CSL)
            loss1_sl   = loss1_sl_1 + loss1_sl_2
            loss1_rec  = F.mse_loss(self.adata1_features, z1)
            loss_1 = self.alpha * loss1_rec + self.beta * loss1_sl

            # ---------- 前向：模态 2 ----------
            h2, z2, ret2, ret2_a = self.model2(
                self.adata2_features, self.adata2_features_a, self.adata2_edge_index
            )
            loss2_sl_1 = self.loss_CSL(ret2,   self.adata2_label_CSL)
            loss2_sl_2 = self.loss_CSL(ret2_a, self.adata2_label_CSL)
            loss2_sl   = loss2_sl_1 + loss2_sl_2
            loss2_rec  = F.mse_loss(self.adata2_features, z2)
            loss_2 = self.alpha * loss2_rec + self.beta * loss2_sl

            ##########两模态间的对齐损失 KIA
            loss_kia = Kernel_identity_aligament_loss(h1, h2)

            E_joint_t, E_1, E_2  = CCAFS_torch(
                H_y=h1,   # 和训练阶段保持一致
                H_z=h2,
                adj=self.adj,
                cca_dim=self.cca_dim,
                w=0.6,     #######Mouse_embryo
                # w=0.8,     ######Human_tonsil
            )

            #########两个模态分别对z_fused解码
            # recon1_z_fused = self.decoder_1(E_joint_t)
            # recon2_z_fused = self.decoder_2(E_joint_t)
            recon1_z_fused = self.decoder_1(E_1)
            recon2_z_fused = self.decoder_2(E_2)
            loss_rna  = F.mse_loss(self.adata1_features, recon1_z_fused)
            loss_atac  = F.mse_loss(self.adata2_features, recon2_z_fused)

            loss_fid = loss_rna*0.2 + loss_atac*0.2
            total_loss = loss_1 + loss_2 + loss_kia + loss_fid

            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()

            #####################

            # ---------- 记录每个 epoch 的 loss ----------
            self.history["total_loss"].append(total_loss.item())
            self.history["loss_1"].append(loss_1.item())
            self.history["loss_2"].append(loss_2.item())
            self.history["loss_ccr"].append(loss_kia.item())
            self.history["loss1_rec"].append(loss1_rec.item())
            self.history["loss1_sl"].append(loss1_sl.item())
            self.history["loss2_rec"].append(loss2_rec.item())
            self.history["loss2_sl"].append(loss2_sl.item())
            self.history["loss_rna"].append(loss_rna.item())
            self.history["loss_atac"].append(loss_atac.item())

            # ---------- 每 10 个 epoch 打印一次 ----------
            if (epoch + 1) % 10 == 0:
                print(
                    f"Epoch [{epoch+1}/{self.epochs}] "
                    f"total={total_loss.item():.4f} "
                    f"loss_1={loss_1.item():.4f} (rec={loss1_rec.item():.4f}, sl={loss1_sl.item():.4f}) "
                    f"loss_2={loss_2.item():.4f} (rec={loss2_rec.item():.4f}, sl={loss2_sl.item():.4f}) "
                    f"ccr={loss_kia.item():.4f} "
                    f"rna={loss_rna.item():.4f} "
                    f"atac={loss_atac.item():.4f}"
                )

        # ====== 画图 ======
        import matplotlib.pyplot as plt

        # 用 history 的长度构造横坐标
        epochs = range(1, len(self.history["total_loss"]) + 1)

        # 图 1
        plt.figure(figsize=(6, 4))
        plt.plot(epochs, self.history["total_loss"], label="total_loss")
        plt.plot(epochs, self.history["loss_1"],     label="loss_1")
        plt.plot(epochs, self.history["loss_2"],     label="loss_2")
        plt.plot(epochs, self.history["loss_ccr"], label="loss_ccr")
        plt.plot(epochs, self.history["loss_rna"], label="loss_rna")
        plt.plot(epochs, self.history["loss_atac"], label="loss_atac")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training losses (total / loss_1 / loss_2 / loss_ccr / loss_rna / loss_atac)")
        plt.legend()
        plt.tight_layout()
        plt.savefig("/home/wangmeng/MuSACL-multi/loss/loss_overall.png", dpi=300)
        plt.show()

        # 图 2
        plt.figure(figsize=(6, 4))
        plt.plot(epochs, self.history["loss_1"],    label="loss_1")
        plt.plot(epochs, self.history["loss1_rec"], label="loss1_rec")
        plt.plot(epochs, self.history["loss1_sl"],  label="loss1_sl")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("RNA modality loss (loss_1 / rec / sl)")
        plt.legend()
        plt.tight_layout()
        plt.savefig("/home/wangmeng/MuSACL-multi/loss/loss_rna.png", dpi=300)
        plt.show()

        # 图 3
        plt.figure(figsize=(6, 4))
        plt.plot(epochs, self.history["loss_2"],    label="loss_2")
        plt.plot(epochs, self.history["loss2_rec"], label="loss2_rec")
        plt.plot(epochs, self.history["loss2_sl"],  label="loss2_sl")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("ATAC modality loss (loss_2 / rec / sl)")
        plt.legend()
        plt.tight_layout()
        plt.savefig("/home/wangmeng/MuSACL-multi/loss/loss_atac.png", dpi=300)
        plt.show()


        # ====== 3) 训练结束后，得到最终 embedding ======
        with torch.no_grad():
            self.model1.eval()
            self.model2.eval()
            
            z1_final, x1_rec_final, _, _ = self.model1(
                self.adata1_features, self.adata1_features_a, self.adata1_edge_index
            )
            z2_final, x2_rec_final, _, _ = self.model2(
                self.adata2_features, self.adata2_features_a, self.adata2_edge_index
            )

            # 这里的 z1_final / z2_final 就是 h2（out_features 维的 embedding）
            self.adata1_emb_rec = z1_final.detach().cpu().numpy()
            self.adata2_emb_rec = z2_final.detach().cpu().numpy()

            # 2) 计算 E_joint（GPU 版 maxfuse_lite_pipeline 已经返回 torch.Tensor）
            E_joint_t, E_1, E_2 = CCAFS_torch(
                H_y=z1_final,   # 和训练阶段保持一致
                H_z=z2_final,
                adj=self.adj,
                cca_dim=self.cca_dim,
                w=0.6,     #######Mouse_embryo
                # w=0.8,     ######Human_tonsil
            )
           
            emb_fuse_t = E_joint_t  #####不拼接直接用maxfuse结果

            ###记融合结果
            emb_fuse_np = emb_fuse_t.detach().cpu().numpy()
            self.adata1.obsm['emb_fused'] = emb_fuse_np
            self.adata2.obsm['emb_fused'] = emb_fuse_np

            ##记CCAFS之前的结果
            self.adata1.obsm['emb'] = self.adata1_emb_rec
            self.adata2.obsm['emb'] = self.adata2_emb_rec

            self.adata1.obsm['co_emb'] = E_1.detach().cpu().numpy()
            self.adata2.obsm['co_emb'] = E_2.detach().cpu().numpy()

            #################################### D matrix heatmap############################
            # ===== 保存 after KIA 的 embedding，用于后续画 D matrix =====
            h1_after_D = z1_final[idx_D].detach().cpu().numpy().astype(np.float32)
            h2_after_D = z2_final[idx_D].detach().cpu().numpy().astype(np.float32)

            self.adata1.uns["kia_D_vis"] = {
                "idx": idx_D.astype(np.int64),
                "before_emb1": h1_before_D,
                "before_emb2": h2_before_D,
                "after_emb1": h1_after_D,
                "after_emb2": h2_after_D,
            }
            #################################### D matrix heatmap############################

            return self.adata1, self.adata2


