"""训练、评估"""
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, accuracy_score


def train_one_epoch(model, loader, optimizer, num_c, device, rt_weight=0.1):
    model.train()
    total_loss = 0
    for batch in loader:
        c = batch["cseqs"].to(device)
        r = batch["rseqs"].to(device)
        rt = batch["rtseqs"].to(device)
        att = batch["attseqs"].to(device)
        cshft = batch["shft_cseqs"].to(device)
        rshft = batch["shft_rseqs"].to(device)
        sm = batch["smasks"].to(device)

        y_pred, aux = model(c, r, rt, att, cshft)
        loss = F.binary_cross_entropy(y_pred[sm], rshft[sm])

        # 辅助任务: 预测作答时间
        if "rt_pred" in aux and "rt_true" in aux:
            rt_loss = F.mse_loss(aux["rt_pred"][sm], aux["rt_true"][sm])
            loss = loss + rt_weight * rt_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate(model, loader, num_c, device):
    model.eval()
    y_true, y_pred_list = [], []
    with torch.no_grad():
        for batch in loader:
            c = batch["cseqs"].to(device)
            r = batch["rseqs"].to(device)
            rt = batch["rtseqs"].to(device)
            att = batch["attseqs"].to(device)
            cshft = batch["shft_cseqs"].to(device)
            rshft = batch["shft_rseqs"].to(device)
            sm = batch["smasks"].to(device)

            pred, _ = model(c, r, rt, att, cshft)
            y_true.extend(rshft[sm].cpu().numpy())
            y_pred_list.extend(pred[sm].cpu().numpy())

    auc = roc_auc_score(y_true, y_pred_list)
    acc = accuracy_score(y_true, (np.array(y_pred_list) > 0.5).astype(int))
    return auc, acc
