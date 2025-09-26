import argparse
import json
import os
import time
from pathlib import Path
from torch.optim import Optimizer
import numpy as np
import math
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

from dataset import MyDataset
from model import BaselineModel
import torch.nn.functional as F

def get_args():
    parser = argparse.ArgumentParser()

    # Train params
    parser.add_argument('--batch_size', default=256, type=int)
    parser.add_argument('--lr', default=0.001, type=float)
    parser.add_argument('--maxlen', default=101, type=int)

    # Baseline Model construction
    parser.add_argument('--hidden_units', default=128, type=int)
    parser.add_argument('--num_blocks', default=8, type=int)
    parser.add_argument('--num_epochs', default=5, type=int)
    parser.add_argument('--num_heads', default=8, type=int)
    parser.add_argument('--dropout_rate', default=0.2, type=float)
    parser.add_argument('--l2_emb', default=1e-5, type=float)
    parser.add_argument('--device', default='cuda', type=str)
    parser.add_argument('--inference_only', action='store_true')
    parser.add_argument('--state_dict_path', default=None, type=str)
    parser.add_argument('--norm_first', action='store_true')
    
    # Mixed Precision Training
    parser.add_argument('--use_amp', action='store_true', help='Enable automatic mixed precision training')

    # MMemb Feature ID
    parser.add_argument('--mm_emb_id', nargs='+', default=['81'], type=str, choices=[str(s) for s in range(81, 87)])

    args = parser.parse_args()

    return args
def compute_infonce_loss(seq_embs, pos_embs, neg_embs, loss_mask):
    hidden_size = neg_embs.size(-1)
    seq_embs = seq_embs.float()
    pos_embs = pos_embs.float()
    neg_embs = neg_embs.float()
    # L2 归一化
    seq_embs = seq_embs / seq_embs.norm(dim=-1, keepdim=True)
    pos_embs = pos_embs / pos_embs.norm(dim=-1, keepdim=True)
    # print(f"seq_embs shape: {seq_embs.shape}, pos_embs shape: {pos_embs.shape}, neg_embs shape: {neg_embs.shape}")
    # 正样本余弦相似度
    pos_logits = F.cosine_similarity(seq_embs, pos_embs, dim=-1).unsqueeze(-1)
    # self.writer.add_scalar("Model/nce_pos_logits", pos_logits.mean().item())

    neg_embs = neg_embs / neg_embs.norm(dim=-1, keepdim=True)

    # 负样本相似度
    neg_embedding_all = neg_embs.reshape(-1, hidden_size)
    neg_logits = torch.matmul(seq_embs, neg_embedding_all.transpose(-1, -2))
    # self.writer.add_scalar("Model/nce_neg_logits", neg_logits.mean().item())
    # print(f"pos_logits shape: {pos_logits.shape}, neg_logits shape: {neg_logits.shape}")
    # 拼接正负样本
    logits = torch.cat([pos_logits, neg_logits], dim=-1)
    temperature = 0.03
    logits = logits[loss_mask.bool()] / temperature

    # 标签为 0（正样本）
    labels = torch.zeros(logits.size(0), device=logits.device, dtype=torch.int64)

    # InfoNCE 损失
    loss = F.cross_entropy(logits, labels)
    return loss
class WarmupCosineScheduler:
    """
    Warmup + Cosine Annealing 学习率调度器
    """
    def __init__(self, optimizer: Optimizer, warmup_steps: int, total_steps: int, 
                 base_lr: float, min_lr: float = 0.0):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.base_lr = base_lr
        self.min_lr = min_lr
        self.current_step = 0

    def step(self):
        """更新学习率"""
        self.current_step += 1
        lr = self.get_lr()
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr
        return lr

    def get_lr(self):
        """计算当前 step 的学习率"""
        if self.current_step < self.warmup_steps:
            # Linear warmup
            return self.base_lr * self.current_step / float(self.warmup_steps)
        else:
            # Cosine annealing
            progress = (self.current_step - self.warmup_steps) / float(self.total_steps - self.warmup_steps)
            cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
            return self.min_lr + (self.base_lr - self.min_lr) * cosine_decay

if __name__ == '__main__':
    Path(os.environ.get('TRAIN_LOG_PATH')).mkdir(parents=True, exist_ok=True)
    Path(os.environ.get('TRAIN_TF_EVENTS_PATH')).mkdir(parents=True, exist_ok=True)
    log_file = open(Path(os.environ.get('TRAIN_LOG_PATH'), 'train.log'), 'w')
    writer = SummaryWriter(os.environ.get('TRAIN_TF_EVENTS_PATH'))
    # global dataset
    data_path = os.environ.get('TRAIN_DATA_PATH')

    args = get_args()
    
    dataset = MyDataset(data_path, args)
    print(f"Length max: {dataset.length_max}, Count: {dataset.count}")
    train_dataset, valid_dataset = torch.utils.data.random_split(dataset, [0.9, 0.1])
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, collate_fn=dataset.collate_fn, pin_memory=True
    )
    valid_loader = DataLoader(
        valid_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, collate_fn=dataset.collate_fn, pin_memory=True
    )
    usernum, itemnum = dataset.usernum, dataset.itemnum
    feat_statistics, feat_types = dataset.feat_statistics, dataset.feature_types
    print(f"User num: {usernum}, Item num: {itemnum}")
    model = BaselineModel(usernum, itemnum, feat_statistics, feat_types, args,dataset).to(args.device)

    for name, param in model.named_parameters():
        try:
            torch.nn.init.xavier_normal_(param.data)
        except Exception:
            pass

    model.pos_emb.weight.data[0, :] = 0
    model.item_emb.weight.data[0, :] = 0
    model.user_emb.weight.data[0, :] = 0
    model.time_emb.weight.data[0,:] = 0
    for k in model.sparse_emb:
        model.sparse_emb[k].weight.data[0, :] = 0

    epoch_start_idx = 1

    

    bce_criterion = torch.nn.BCEWithLogitsLoss(reduction='mean')
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.98))
    scheduler= WarmupCosineScheduler(
        optimizer=optimizer,
        warmup_steps=len(train_loader) * args.num_epochs * 0.1,
        total_steps=len(train_loader) * args.num_epochs,
        min_lr=1e-5,
        base_lr=1e-3
    )
    
    # Initialize mixed precision training
    scaler = GradScaler() if args.use_amp else None
    if args.use_amp:
        print("🚀 Mixed Precision Training enabled")
    best_val_ndcg, best_val_hr = 0.0, 0.0
    best_test_ndcg, best_test_hr = 0.0, 0.0
    T = 0.0
    t0 = time.time()
    global_step = 0
    print("Start training")
    for epoch in range(epoch_start_idx, args.num_epochs + 1):
        model.train()
        if args.inference_only:
            break
        for step, batch in tqdm(enumerate(train_loader), total=len(train_loader)):
            seq, pos, neg, token_type, next_token_type, next_action_type, seq_feat, pos_feat, neg_feat,time_buckets = batch
            seq = seq.to(args.device)
            pos = pos.to(args.device)
            neg = neg.to(args.device)
            
            optimizer.zero_grad()
            
            # Get learning rate before forward pass
            lr = scheduler.get_lr()
            
            # Use autocast for mixed precision training
            if args.use_amp:
                with autocast():
                    pos_logits, neg_logits, log_feats, loss_mask, pos_embs, neg_embs = model(
                        seq, pos, neg, token_type, next_token_type, next_action_type, seq_feat, pos_feat, neg_feat,time_buckets
                    )
                    pos_labels, neg_labels = torch.ones(pos_logits.shape, device=args.device), torch.zeros(
                        neg_logits.shape, device=args.device
                    )
                    indices = np.where(next_token_type == 1)
                    # loss_mask=(next_token_type==1)
                    loss=compute_infonce_loss(seq_embs=log_feats, pos_embs=pos_embs, neg_embs=neg_embs, loss_mask=loss_mask)
                    # loss = bce_criterion(pos_logits[indices], pos_labels[indices])
                    # loss += bce_criterion(neg_logits[indices], neg_labels[indices])
                    
                    # Add L2 regularization
                    for param in model.item_emb.parameters():
                        loss += args.l2_emb * torch.norm(param)
            else:
                pos_logits, neg_logits, log_feats, loss_mask, pos_embs, neg_embs = model(
                    seq, pos, neg, token_type, next_token_type, next_action_type, seq_feat, pos_feat, neg_feat,time_buckets
                )
                pos_labels, neg_labels = torch.ones(pos_logits.shape, device=args.device), torch.zeros(
                    neg_logits.shape, device=args.device
                )
                indices = np.where(next_token_type == 1)
                # loss_mask=(next_token_type==1)
                loss=compute_infonce_loss(seq_embs=log_feats, pos_embs=pos_embs, neg_embs=neg_embs, loss_mask=loss_mask)
                # loss = bce_criterion(pos_logits[indices], pos_labels[indices])
                # loss += bce_criterion(neg_logits[indices], neg_labels[indices])
                
                # Add L2 regularization
                for param in model.item_emb.parameters():
                    loss += args.l2_emb * torch.norm(param)

            # Log training information
            log_data = {
                'global_step': global_step, 
                'loss': loss.item(), 
                'epoch': epoch, 
                'time': time.time(),
                'lr': lr
            }
            
            # Add mixed precision info if enabled
            if args.use_amp and scaler is not None:
                log_data['scaler_scale'] = scaler.get_scale()
            
            log_json = json.dumps(log_data)
            log_file.write(log_json + '\n')
            log_file.flush()
            print(log_json)

            writer.add_scalar('Loss/train', loss.item(), global_step)
            writer.add_scalar('Learning_Rate', lr, global_step)
            
            # Add mixed precision scaler info to tensorboard
            if args.use_amp and scaler is not None:
                writer.add_scalar('Mixed_Precision/Scale', scaler.get_scale(), global_step)

            global_step += 1

            # Backward pass with mixed precision
            if args.use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            
            # Update learning rate
            scheduler.step()

        model.eval()
        valid_loss_sum = 0
        with torch.no_grad():  # Disable gradient computation for validation
            for step, batch in tqdm(enumerate(valid_loader), total=len(valid_loader)):
                seq, pos, neg, token_type, next_token_type, next_action_type, seq_feat, pos_feat, neg_feat,time_buckets = batch
                seq = seq.to(args.device)
                pos = pos.to(args.device)
                neg = neg.to(args.device)
                
                # Use autocast for validation if mixed precision is enabled
                if args.use_amp:
                    with autocast():
                        pos_logits, neg_logits, log_feats, loss_mask, pos_embs, neg_embs = model(
                            seq, pos, neg, token_type, next_token_type, next_action_type, seq_feat, pos_feat, neg_feat,time_buckets
                        )
                        pos_labels, neg_labels = torch.ones(pos_logits.shape, device=args.device), torch.zeros(
                            neg_logits.shape, device=args.device
                        )
                        indices = np.where(next_token_type == 1)
                        loss=compute_infonce_loss(seq_embs=log_feats, pos_embs=pos_embs, neg_embs=neg_embs, loss_mask=loss_mask)
                        # loss = bce_criterion(pos_logits[indices], pos_labels[indices])
                        # loss += bce_criterion(neg_logits[indices], neg_labels[indices])
                else:
                    pos_logits, neg_logits, log_feats, loss_mask, pos_embs, neg_embs = model(
                        seq, pos, neg, token_type, next_token_type, next_action_type, seq_feat, pos_feat, neg_feat,time_buckets
                    )
                    pos_labels, neg_labels = torch.ones(pos_logits.shape, device=args.device), torch.zeros(
                        neg_logits.shape, device=args.device
                    )
                    indices = np.where(next_token_type == 1)
                    loss=compute_infonce_loss(seq_embs=log_feats, pos_embs=pos_embs, neg_embs=neg_embs, loss_mask=loss_mask)
                    # loss = bce_criterion(pos_logits[indices], pos_labels[indices])
                    # loss += bce_criterion(neg_logits[indices], neg_labels[indices])
                
                valid_loss_sum += loss.item()
        valid_loss_sum /= len(valid_loader)
        writer.add_scalar('Loss/valid', valid_loss_sum, global_step)

        save_dir = Path(os.environ.get('TRAIN_CKPT_PATH'), f"global_step{global_step}.valid_loss={valid_loss_sum:.4f}")
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_dir / "model.pt")

    print("Done")
    writer.close()
    log_file.close()
