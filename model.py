from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from dataset import save_emb


class FlashMultiHeadAttention(torch.nn.Module):
    def __init__(self, hidden_units, num_heads, dropout_rate):
        super(FlashMultiHeadAttention, self).__init__()

        self.hidden_units = hidden_units
        self.num_heads = num_heads
        self.head_dim = hidden_units // num_heads
        self.dropout_rate = dropout_rate

        assert hidden_units % num_heads == 0, "hidden_units must be divisible by num_heads"

        self.q_linear = torch.nn.Linear(hidden_units, hidden_units)
        self.k_linear = torch.nn.Linear(hidden_units, hidden_units)
        self.v_linear = torch.nn.Linear(hidden_units, hidden_units)
        self.out_linear = torch.nn.Linear(hidden_units, hidden_units)

    def forward(self, query, key, value, attn_mask=None):
        batch_size, seq_len, _ = query.size()
        _, seq_len1, _ = key.size()
        # 计算Q, K, V
        # B，SEQ，DIM
        Q = self.q_linear(query)
        K = self.k_linear(key)
        V = self.v_linear(value)

        # reshape为multi-head格式
        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_len1, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len1, self.num_heads, self.head_dim).transpose(1, 2)

        if hasattr(F, 'scaled_dot_product_attention'):
            # PyTorch 2.0+ 使用内置的Flash Attention
            attn_output = F.scaled_dot_product_attention(
                Q, K, V, dropout_p=self.dropout_rate if self.training else 0.0, attn_mask=attn_mask.unsqueeze(1)
            )
        else:
            # 降级到标准注意力机制
            scale = (self.head_dim) ** -0.5
            scores = torch.matmul(Q, K.transpose(-2, -1)) * scale
            # (batch_size,num_heads,seq_len,1)
            # mask(batch_size,1,max_len,1)
            if attn_mask is not None:
                scores.masked_fill_(attn_mask.unsqueeze(1).logical_not(), float('-inf'))

            attn_weights = F.softmax(scores, dim=-1)
            attn_weights = F.dropout(attn_weights, p=self.dropout_rate, training=self.training)
            attn_output = torch.matmul(attn_weights, V)

        # reshape回原来的格式
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_units)

        # 最终的线性变换
        output = self.out_linear(attn_output)

        return output,None


class PointWiseFeedForward(torch.nn.Module):
    def __init__(self, hidden_units, dropout_rate):
        super(PointWiseFeedForward, self).__init__()

        self.conv1 = torch.nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout1 = torch.nn.Dropout(p=dropout_rate)
        self.relu = torch.nn.ReLU()
        self.conv2 = torch.nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout2 = torch.nn.Dropout(p=dropout_rate)

    def forward(self, inputs):
        outputs = self.dropout2(self.conv2(self.relu(self.dropout1(self.conv1(inputs.transpose(-1, -2))))))
        outputs = outputs.transpose(-1, -2)  # as Conv1D requires (N, C, Length)
        return outputs


class BaselineModel(torch.nn.Module):
    """
    Args:
        user_num: 用户数量
        item_num: 物品数量
        feat_statistics: 特征统计信息，key为特征ID，value为特征数量
        feat_types: 各个特征的特征类型，key为特征类型名称，value为包含的特征ID列表，包括user和item的sparse, array, emb, continual类型
        args: 全局参数

    Attributes:
        user_num: 用户数量
        item_num: 物品数量
        dev: 设备
        norm_first: 是否先归一化
        maxlen: 序列最大长度
        item_emb: Item Embedding Table
        user_emb: User Embedding Table
        sparse_emb: 稀疏特征Embedding Table
        emb_transform: 多模态特征的线性变换
        userdnn: 用户特征拼接后经过的全连接层
        itemdnn: 物品特征拼接后经过的全连接层
    """

    def __init__(self, user_num, item_num, feat_statistics, feat_types, args,dataset):  #
        super(BaselineModel, self).__init__()

        self.user_num = user_num
        self.item_num = item_num
        self.dev = args.device
        self.norm_first = args.norm_first
        self.maxlen = args.maxlen
        # TODO: loss += args.l2_emb for regularizing embedding vectors during training
        # https://stackoverflow.com/questions/42704283/adding-l1-l2-regularization-in-pytorch
        self.dataset=dataset
        self.item_emb = torch.nn.Embedding(self.item_num + 1, args.hidden_units, padding_idx=0)
        self.user_emb = torch.nn.Embedding(self.user_num + 1, args.hidden_units, padding_idx=0)
        self.pos_emb = torch.nn.Embedding(2 * args.maxlen + 1, args.hidden_units, padding_idx=0)
        self.time_emb= torch.nn.Embedding(len(dataset.bins)+1,args.hidden_units,padding_idx=0)
        self.emb_dropout = torch.nn.Dropout(p=args.dropout_rate)
        self.sparse_emb = torch.nn.ModuleDict()
        self.emb_transform = torch.nn.ModuleDict()

        self.attention_layernorms = torch.nn.ModuleList()  # to be Q for self-attention
        self.attention_layers = torch.nn.ModuleList()
        self.cross_attention_layers = torch.nn.ModuleList()
        self.forward_layernorms = torch.nn.ModuleList()
        self.cross_layernorms = torch.nn.ModuleList()
        self.forward_layers = torch.nn.ModuleList()

        self._init_feat_info(feat_statistics, feat_types)

        userdim = args.hidden_units * (len(self.USER_SPARSE_FEAT) + 1 + len(self.USER_ARRAY_FEAT)) + len(
            self.USER_CONTINUAL_FEAT
        ) 
        itemdim = (
            args.hidden_units * (len(self.ITEM_SPARSE_FEAT) + 1 + len(self.ITEM_ARRAY_FEAT))
            + len(self.ITEM_CONTINUAL_FEAT)
            + args.hidden_units * len(self.ITEM_EMB_FEAT) 
        )
        print(f"userdim is {userdim},itemdim is {itemdim}")
        self.userdnn = torch.nn.Linear(userdim, args.hidden_units)
        self.itemdnn = torch.nn.Linear(itemdim, args.hidden_units)

        self.last_layernorm = torch.nn.LayerNorm(args.hidden_units, eps=1e-8)

        for _ in range(args.num_blocks):

            new_cross_attn_layer = FlashMultiHeadAttention(
                args.hidden_units, args.num_heads, args.dropout_rate
            )
            self.cross_attention_layers.append(new_cross_attn_layer)
            
            new_cross_layernorm = torch.nn.LayerNorm(args.hidden_units, eps=1e-8)
            self.cross_layernorms.append(new_cross_layernorm)

            new_attn_layernorm = torch.nn.LayerNorm(args.hidden_units, eps=1e-8)
            self.attention_layernorms.append(new_attn_layernorm)

            new_attn_layer = FlashMultiHeadAttention(
                args.hidden_units, args.num_heads, args.dropout_rate
            )  # 优化：用FlashAttention替代标准Attention
            self.attention_layers.append(new_attn_layer)

            new_fwd_layernorm = torch.nn.LayerNorm(args.hidden_units, eps=1e-8)
            self.forward_layernorms.append(new_fwd_layernorm)

            new_fwd_layer = PointWiseFeedForward(args.hidden_units, args.dropout_rate)
            self.forward_layers.append(new_fwd_layer)

        for k in self.USER_SPARSE_FEAT:
            self.sparse_emb[k] = torch.nn.Embedding(self.USER_SPARSE_FEAT[k] + 1, args.hidden_units, padding_idx=0)
        for k in self.ITEM_SPARSE_FEAT:
            self.sparse_emb[k] = torch.nn.Embedding(self.ITEM_SPARSE_FEAT[k] + 1, args.hidden_units, padding_idx=0)
        for k in self.ITEM_ARRAY_FEAT:
            self.sparse_emb[k] = torch.nn.Embedding(self.ITEM_ARRAY_FEAT[k] + 1, args.hidden_units, padding_idx=0)
        for k in self.USER_ARRAY_FEAT:
            self.sparse_emb[k] = torch.nn.Embedding(self.USER_ARRAY_FEAT[k] + 1, args.hidden_units, padding_idx=0)
        for k in self.ITEM_EMB_FEAT:
            self.emb_transform[k] = torch.nn.Linear(self.ITEM_EMB_FEAT[k], args.hidden_units)

    def _init_feat_info(self, feat_statistics, feat_types):
        """
        将特征统计信息（特征数量）按特征类型分组产生不同的字典，方便声明稀疏特征的Embedding Table

        Args:
            feat_statistics: 特征统计信息，key为特征ID，value为特征数量
            feat_types: 各个特征的特征类型，key为特征类型名称，value为包含的特征ID列表，包括user和item的sparse, array, emb, continual类型
        """
        self.USER_SPARSE_FEAT = {k: feat_statistics[k] for k in feat_types['user_sparse']}
        self.USER_CONTINUAL_FEAT = feat_types['user_continual']
        self.ITEM_SPARSE_FEAT = {k: feat_statistics[k] for k in feat_types['item_sparse']}
        self.ITEM_CONTINUAL_FEAT = feat_types['item_continual']
        self.USER_ARRAY_FEAT = {k: feat_statistics[k] for k in feat_types['user_array']}
        self.ITEM_ARRAY_FEAT = {k: feat_statistics[k] for k in feat_types['item_array']}
        EMB_SHAPE_DICT = {"81": 32, "82": 1024, "83": 3584, "84": 4096, "85": 3584, "86": 3584}
        self.ITEM_EMB_FEAT = {k: EMB_SHAPE_DICT[k] for k in feat_types['item_emb']}  # 记录的是不同多模态特征的维度

    

    def feat2emb(self, seq, feature_array, time_buckets=None,mask=None, include_user=False):
        """
        Args:
            seq: 序列ID
            feature_array: 特征list，每个元素为当前时刻的特征字典
            mask: 掩码，1表示item，2表示user
            include_user: 是否处理用户特征，在两种情况下不打开：1) 训练时在转换正负样本的特征时（因为正负样本都是item）;2) 生成候选库item embedding时。

        Returns:
            seqs_emb: 序列特征的Embedding
        """
        seq = seq.to(self.dev)
        # pre-compute embedding
        if include_user:
            user_mask = (mask == 2).to(self.dev)
            item_mask = (mask == 1).to(self.dev)
            user_embedding = self.user_emb(user_mask * seq)
            item_embedding = self.item_emb(item_mask * seq)
            item_feat_list = [item_embedding]
            user_feat_list = [user_embedding]
            if time_buckets is not None:
                time_buckets = time_buckets.to(self.dev)
                user_time_embs = self.time_emb(user_mask * time_buckets)   # (B, L, d)
                user_feat_list.append(user_time_embs)
                item_time_embs = self.time_emb(item_mask * time_buckets)   # (B, L, d)
                item_feat_list.append(item_time_embs)
        else:
            item_embedding = self.item_emb(seq)
            item_feat_list = [item_embedding]
            if time_buckets is not None:
                time_buckets = time_buckets.to(self.dev)
                item_time_embs = self.time_emb(time_buckets)   # (B, L, d)
                item_feat_list.append(item_time_embs)
        
       
        
        # batch-process all feature types
        all_feat_types = [
            (self.ITEM_SPARSE_FEAT, 'item_sparse', item_feat_list),
            (self.ITEM_ARRAY_FEAT, 'item_array', item_feat_list),
            (self.ITEM_CONTINUAL_FEAT, 'item_continual', item_feat_list),
        ]

        if include_user:
            all_feat_types.extend(
                [
                    (self.USER_SPARSE_FEAT, 'user_sparse', user_feat_list),
                    (self.USER_ARRAY_FEAT, 'user_array', user_feat_list),
                    (self.USER_CONTINUAL_FEAT, 'user_continual', user_feat_list),
                ]
            )

        # batch-process each feature type
        for feat_dict, feat_type, feat_list in all_feat_types:
            if not feat_dict:
                continue

            for k in feat_dict:
                tensor_feature = self.dataset.feat2tensor(feature_array, k).to(self.dev)

                if feat_type.endswith('sparse'):
                    feat_list.append(self.sparse_emb[k](tensor_feature))
                elif feat_type.endswith('array'):
                    feat_list.append(self.sparse_emb[k](tensor_feature).sum(2))
                elif feat_type.endswith('continual'):
                    feat_list.append(tensor_feature.unsqueeze(2))

        for k in self.ITEM_EMB_FEAT:
            # 使用dataset中的方法处理多模态特征
            tensor_feature = self.dataset.feat2emb_tensor(feature_array, k, self.ITEM_EMB_FEAT[k]).to(self.dev)
            item_feat_list.append(self.emb_transform[k](tensor_feature))

        # merge features
        all_item_emb = torch.cat(item_feat_list, dim=2)
        print(time_buckets == None )
        print(f"all_item_emb is :{all_item_emb.shape}")
        all_item_emb = torch.relu(self.itemdnn(all_item_emb))
        if include_user:
            all_user_emb = torch.cat(user_feat_list, dim=2)
            # mask = (all_user_emb == 0).all(dim=-1)   # shape [128, 102], True 表示这一位置全0

            # # 每个序列里有多少位置是全0
            # zero_count_per_seq = mask.sum(dim=1)     # shape [128]

            # # 整个 batch 里一共有多少全0向量
            # total_zero_count = mask.sum()
            # # print(f"total_zero_count is :{total_zero_count},zero_count_per_seq:{zero_count_per_seq}")
            # # print(f"all_user_emb is :{all_user_emb.shape}")
            all_user_emb = torch.relu(self.userdnn(all_user_emb))
            
            seqs_emb = all_item_emb + all_user_emb
            user_emb = (all_user_emb.sum(dim=1) / (all_user_emb!=0).any(-1).sum(dim=1, keepdim=True))  
            user_emb=user_emb.unsqueeze(1)
            return seqs_emb, all_item_emb, user_emb
        else:
            seqs_emb = all_item_emb
            return seqs_emb

    def log2feats(self, log_seqs, time_buckets , mask, seq_feature):
        """
        Args:
            log_seqs: 序列ID
            mask: token类型掩码，1表示item token，2表示user token
            seq_feature: 序列特征list，每个元素为当前时刻的特征字典

        Returns:
            seqs_emb: 序列的Embedding，形状为 [batch_size, maxlen, hidden_units]
        """
        batch_size = log_seqs.shape[0]
        maxlen = log_seqs.shape[1]
        seqs ,all_item_emb,all_user_emb= self.feat2emb(log_seqs, seq_feature, time_buckets=None,mask=mask, include_user=True)
        
        seqs *= self.item_emb.embedding_dim**0.5

        if time_buckets is not None:
            time_buckets = time_buckets.to(self.dev)                     # [B, L]
            time_embs = self.time_emb(time_buckets)                     # [B, L, d_time]
                        
            seqs = seqs + time_embs     

        poss = torch.arange(1, maxlen + 1, device=self.dev).unsqueeze(0).expand(batch_size, -1).clone()
        poss *= log_seqs != 0
        seqs += self.pos_emb(poss)
        seqs = self.emb_dropout(seqs)
        
        maxlen = seqs.shape[1]
        ones_matrix = torch.ones((maxlen, maxlen), dtype=torch.bool, device=self.dev)
        attention_mask_tril = torch.tril(ones_matrix)

        cross_mask_pad = (mask == 1).to(self.dev)

        attention_mask_pad = (mask != 0).to(self.dev)
        attention_mask = attention_mask_tril.unsqueeze(0) & attention_mask_pad.unsqueeze(1)
        
        # mha_user = self.cross_attention_layers(all_item_emb, all_user_emb, all_user_emb, attn_mask=cross_mask_pad.unsqueeze(2))
        # print(f"type of seqs is :{type(seqs)},type of mha_user is :{type(mha_user)}")
        # seqs = seqs + mha_user[0]

        # # 再 self-attention 建模序列依赖
        # for layer in self.self_attention_layers:
        #     mha_item = layer(item_embs, item_embs, item_embs, attn_mask=item_mask)
        #     item_embs = item_embs + mha_item
        #     item_embs = layer_norm(item_embs)

        # # 最终 seqs_emb
        # seqs_emb = item_embs
        for i in range(len(self.attention_layers)):
            if self.norm_first:

                seqs = self.cross_layernorms[i](seqs)
                seqs = seqs + self.cross_attention_layers[i](seqs, all_user_emb, all_user_emb, attn_mask=cross_mask_pad.unsqueeze(2))

                x = self.attention_layernorms[i](seqs)
                mha_outputs, _ = self.attention_layers[i](x, x, x, attn_mask=attention_mask)
                seqs = seqs + mha_outputs
                seqs = seqs + self.forward_layers[i](self.forward_layernorms[i](seqs))
            else:
                cross_out, _ = self.cross_attention_layers[i](
                    seqs, all_user_emb, all_user_emb,
                    attn_mask=cross_mask_pad.unsqueeze(2)
                )
                seqs = seqs + cross_out
                seqs = self.cross_layernorms[i](seqs)

                mha_outputs, _ = self.attention_layers[i](seqs, seqs, seqs, attn_mask=attention_mask)
                seqs = self.attention_layernorms[i](seqs + mha_outputs)
                seqs = self.forward_layernorms[i](seqs + self.forward_layers[i](seqs))

        log_feats = self.last_layernorm(seqs)

        return log_feats

    def forward(
        self, user_item, pos_seqs, neg_seqs, mask, next_mask, next_action_type, seq_feature, pos_feature, neg_feature,time_buckets
    ):
        """
        训练时调用，计算正负样本的logits

        Args:
            user_item: 用户序列ID
            pos_seqs: 正样本序列ID
            neg_seqs: 负样本序列ID
            mask: token类型掩码，1表示item token，2表示user token
            next_mask: 下一个token类型掩码，1表示item token，2表示user token
            next_action_type: 下一个token动作类型，0表示曝光，1表示点击
            seq_feature: 序列特征list，每个元素为当前时刻的特征字典
            pos_feature: 正样本特征list，每个元素为当前时刻的特征字典
            neg_feature: 负样本特征list，每个元素为当前时刻的特征字典

        Returns:
            pos_logits: 正样本logits，形状为 [batch_size, maxlen]
            neg_logits: 负样本logits，形状为 [batch_size, maxlen]
        """
        log_feats = self.log2feats(user_item, time_buckets,mask, seq_feature)
        loss_mask = (next_mask == 1).to(self.dev)

        pos_embs = self.feat2emb(pos_seqs, pos_feature, include_user=False)
        neg_embs = self.feat2emb(neg_seqs, neg_feature, include_user=False)

        pos_logits = (log_feats * pos_embs).sum(dim=-1)
        neg_logits = (log_feats * neg_embs).sum(dim=-1)
        pos_logits = pos_logits * loss_mask
        neg_logits = neg_logits * loss_mask

        return pos_logits, neg_logits,log_feats,loss_mask,pos_embs,neg_embs

    def predict(self, log_seqs, seq_feature, mask,time_buckets):
        """
        计算用户序列的表征
        Args:
            log_seqs: 用户序列ID
            seq_feature: 序列特征list，每个元素为当前时刻的特征字典
            mask: token类型掩码，1表示item token，2表示user token
        Returns:
            final_feat: 用户序列的表征，形状为 [batch_size, hidden_units]
        """
        log_feats = self.log2feats(log_seqs, time_buckets,mask, seq_feature)

        final_feat = log_feats[:, -1, :]

        return final_feat

    def save_item_emb(self, item_ids, retrieval_ids, feat_dict, save_path, batch_size=1024):
        """
        生成候选库item embedding，用于检索

        Args:
            item_ids: 候选item ID（re-id形式）
            retrieval_ids: 候选item ID（检索ID，从0开始编号，检索脚本使用）
            feat_dict: 训练集所有item特征字典，key为特征ID，value为特征值
            save_path: 保存路径
            batch_size: 批次大小
        """
        all_embs = []

        for start_idx in tqdm(range(0, len(item_ids), batch_size), desc="Saving item embeddings"):
            end_idx = min(start_idx + batch_size, len(item_ids))

            item_seq = torch.tensor(item_ids[start_idx:end_idx], device=self.dev).unsqueeze(0)
            batch_feat = []
            for i in range(start_idx, end_idx):
                batch_feat.append(feat_dict[i])

            batch_feat = np.array(batch_feat, dtype=object)

            batch_emb = self.feat2emb(item_seq, [batch_feat], include_user=False).squeeze(0)
            batch_emb=torch.nn.functional.normalize(batch_emb, p=2, dim=1)
            all_embs.append(batch_emb.detach().cpu().numpy().astype(np.float32))

        # 合并所有批次的结果并保存
        final_ids = np.array(retrieval_ids, dtype=np.uint64).reshape(-1, 1)
        final_embs = np.concatenate(all_embs, axis=0)
        save_emb(final_embs, Path(save_path, 'embedding.fbin'))
        save_emb(final_ids, Path(save_path, 'id.u64bin'))

    def fast_retrieval(self, user_emb, item_emb, top_k=100, batch_size=10000):
        """
        使用PyTorch矩陣乘法進行快速檢索，替代faiss
        
        Args:
            user_emb: 用戶embedding, shape [num_users, hidden_dim]
            item_emb: 物品embedding, shape [num_items, hidden_dim]
            top_k: 返回前k個最相似的物品
            batch_size: 批次大小，避免顯存不足
            
        Returns:
            top_indices: 每個用戶的前k個最相似物品索引, shape [num_users, top_k]
            top_scores: 每個用戶的前k個最相似物品分數, shape [num_users, top_k]
        """
        num_users = user_emb.shape[0]
        num_items = item_emb.shape[0]
        hidden_dim = user_emb.shape[1]
        
        # 確保embedding已經L2歸一化
        user_emb = torch.nn.functional.normalize(user_emb, p=2, dim=1)
        item_emb = torch.nn.functional.normalize(item_emb, p=2, dim=1)
        
        # 初始化結果
        top_indices = torch.zeros((num_users, top_k), dtype=torch.long, device=self.dev)
        top_scores = torch.zeros((num_users, top_k), dtype=torch.float32, device=self.dev)
        
        # 分批處理用戶
        for user_start in tqdm(range(0, num_users, batch_size), desc="Processing users"):
            user_end = min(user_start + batch_size, num_users)
            user_batch = user_emb[user_start:user_end]  # [batch_size, hidden_dim]
            
            # 分批處理物品
            batch_top_indices = torch.zeros((user_end - user_start, top_k), dtype=torch.long, device=self.dev)
            batch_top_scores = torch.zeros((user_end - user_start, top_k), dtype=torch.float32, device=self.dev)
            
            for item_start in range(0, num_items, batch_size):
                item_end = min(item_start + batch_size, num_items)
                item_batch = item_emb[item_start:item_end]  # [item_batch_size, hidden_dim]
                
                # 計算相似度矩陣
                similarity = torch.matmul(user_batch, item_batch.transpose(0, 1))  # [user_batch_size, item_batch_size]
                
                # 更新當前批次的最佳結果
                for i in range(user_end - user_start):
                    # 獲取當前用戶與所有物品的相似度
                    user_similarity = similarity[i]  # [item_batch_size]
                    
                    # 與之前的結果合併
                    if item_start == 0:
                        # 第一批，直接使用當前結果
                        current_top_k_values, current_top_k_indices = torch.topk(user_similarity, min(top_k, len(user_similarity)))
                        batch_top_scores[i, :len(current_top_k_values)] = current_top_k_values
                        batch_top_indices[i, :len(current_top_k_indices)] = current_top_k_indices + item_start
                    else:
                        # 合併當前批次與之前的結果
                        combined_scores = torch.cat([batch_top_scores[i, :top_k], user_similarity])
                        combined_indices = torch.cat([batch_top_indices[i, :top_k], torch.arange(item_start, item_end, device=self.dev)])
                        
                        # 重新排序
                        top_k_values, top_k_indices = torch.topk(combined_scores, top_k)
                        batch_top_scores[i, :top_k] = top_k_values
                        batch_top_indices[i, :top_k] = combined_indices[top_k_indices]
            
            # 保存當前批次的結果
            top_indices[user_start:user_end] = batch_top_indices
            top_scores[user_start:user_end] = batch_top_scores
        
        return top_indices, top_scores

    def batch_retrieval(self, user_embs, item_embs, top_k=100, user_batch_size=1000, item_batch_size=10000):
        """
        更高效的批次檢索方法，使用更小的批次避免顯存問題
        
        Args:
            user_embs: 用戶embedding, shape [num_users, hidden_dim]
            item_embs: 物品embedding, shape [num_items, hidden_dim]
            top_k: 返回前k個最相似的物品
            user_batch_size: 用戶批次大小
            item_batch_size: 物品批次大小
            
        Returns:
            all_top_indices: 每個用戶的前k個最相似物品索引
            all_top_scores: 每個用戶的前k個最相似物品分數
        """
        num_users = user_embs.shape[0]
        num_items = item_embs.shape[0]
        
        # 確保embedding已經L2歸一化
        user_embs = torch.nn.functional.normalize(user_embs, p=2, dim=1)
        item_embs = torch.nn.functional.normalize(item_embs, p=2, dim=1)
        
        all_top_indices = []
        all_top_scores = []
        
        # 分批處理用戶
        for user_start in tqdm(range(0, num_users, user_batch_size), desc="Processing users"):
            user_end = min(user_start + user_batch_size, num_users)
            user_batch = user_embs[user_start:user_end]
            
            # 為當前批次用戶初始化結果
            batch_top_scores = torch.full((user_end - user_start, top_k), float('-inf'), device=self.dev)
            batch_top_indices = torch.zeros((user_end - user_start, top_k), dtype=torch.long, device=self.dev)
            
            # 分批處理物品
            for item_start in range(0, num_items, item_batch_size):
                item_end = min(item_start + item_batch_size, num_items)
                item_batch = item_embs[item_start:item_end]
                
                # 計算相似度
                similarity = torch.matmul(user_batch, item_batch.transpose(0, 1))
                
                # 更新top-k結果
                for i in range(user_end - user_start):
                    # 獲取當前用戶的相似度
                    user_sim = similarity[i]
                    
                    # 與現有結果合併並保持top-k
                    combined_scores = torch.cat([batch_top_scores[i], user_sim])
                    combined_indices = torch.cat([batch_top_indices[i], torch.arange(item_start, item_end, device=self.dev)])
                    
                    # 重新排序
                    top_k_values, top_k_indices = torch.topk(combined_scores, top_k)
                    batch_top_scores[i] = top_k_values
                    batch_top_indices[i] = combined_indices[top_k_indices]
            
            all_top_indices.append(batch_top_indices.cpu())
            all_top_scores.append(batch_top_scores.cpu())
        
        # 合併所有批次結果
        all_top_indices = torch.cat(all_top_indices, dim=0)
        all_top_scores = torch.cat(all_top_scores, dim=0)
        
        return all_top_indices, all_top_scores
