"""MS-KT v2 — Multi-Signal Knowledge Tracing with Conditional Encoding"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DKT_LSTM(nn.Module):
    """DKT baseline (LSTM)"""
    def __init__(self, num_c, emb_size=64, dropout=0.1):
        super().__init__()
        self.num_c = num_c
        self.interaction_emb = nn.Embedding(num_c * 2, emb_size)
        self.lstm = nn.LSTM(emb_size, emb_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(emb_size, num_c)

    def forward(self, q, r, rt=None, att=None, q_next=None):
        x = q + self.num_c * r.long()
        h = self.interaction_emb(x)
        h, _ = self.lstm(h)
        h = self.dropout(h)
        y = torch.sigmoid(self.out(h))
        if q_next is not None:
            return (y * F.one_hot(q_next, self.num_c).float()).sum(-1), {}
        return y, {}


class MS_KT(nn.Module):
    """MS-KT v2: 条件 RT 编码 + 信号门控

    优化点:
    1. 条件 RT 编码: RT 的语义依赖正确性（快对≠快错）
    2. 信号门控: 动态加权三个信号的贡献
    3. 多任务: 主任务(正确性) + 辅助任务(RT 预测)
    """
    def __init__(self, num_c, emb_size=64, max_attempts=10, dropout=0.1):
        super().__init__()
        self.num_c = num_c
        self.emb_size = emb_size
        self.interaction_emb = nn.Embedding(num_c * 2, emb_size)

        # 条件 RT 编码: 输入 (rt, correctness) 而非仅 rt
        self.rt_encoder = nn.Sequential(
            nn.Linear(2, emb_size // 2),
            nn.ReLU(),
            nn.Linear(emb_size // 2, emb_size),
        )

        # 尝试次数编码
        self.att_emb = nn.Embedding(max_attempts + 1, emb_size // 4)

        # 信号门控: 动态加权 (interaction, RT, attempt) 三信号
        att_dim = emb_size // 4
        self.signal_gate = nn.Sequential(
            nn.Linear(emb_size + emb_size + att_dim, emb_size),
            nn.Sigmoid(),
        )

        # 融合
        self.fusion = nn.Linear(emb_size + emb_size + att_dim, emb_size)

        self.lstm = nn.LSTM(emb_size, emb_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)

        # 主任务 + 辅助任务
        self.out = nn.Linear(emb_size, num_c)
        self.rt_predictor = nn.Linear(emb_size, 1)

    def forward(self, q, r, rt, att, q_next=None):
        # 交互编码
        x = q + self.num_c * r.long()
        h_int = self.interaction_emb(x)           # (B, T, emb)

        # 条件 RT 编码: (rt, correctness) 联合输入
        rt_input = torch.cat([rt.unsqueeze(-1), r.unsqueeze(-1)], dim=-1)  # (B, T, 2)
        h_rt = self.rt_encoder(rt_input)           # (B, T, emb)

        # 尝试次数编码
        h_att = self.att_emb(att)                  # (B, T, emb//4)

        # 信号门控
        concat = torch.cat([h_int, h_rt, h_att], dim=-1)
        gate = self.signal_gate(concat)            # (B, T, emb)

        # 门控调制
        h_int_g = gate * h_int
        h_rt_g = gate * h_rt
        h_att_g = gate[:, :, :self.emb_size // 4] * h_att

        # 融合
        h = self.fusion(torch.cat([h_int_g, h_rt_g, h_att_g], dim=-1))

        # LSTM
        h, _ = self.lstm(h)
        h = self.dropout(h)

        # 输出
        y = torch.sigmoid(self.out(h))
        rt_pred = self.rt_predictor(h).squeeze(-1)

        if q_next is not None:
            pred = (y * F.one_hot(q_next, self.num_c).float()).sum(-1)
            return pred, {"rt_pred": rt_pred, "rt_true": rt}
        return y, {"rt_pred": rt_pred, "rt_true": rt}


class simpleKT(nn.Module):
    """simpleKT baseline (NeurIPS 2024 Workshop)
    question-response embedding + FFN + LSTM
    """
    def __init__(self, num_c, emb_size=64, dropout=0.1):
        super().__init__()
        self.num_c = num_c
        self.q_emb = nn.Embedding(num_c, emb_size)
        self.r_emb = nn.Embedding(2, emb_size)
        self.ffn = nn.Sequential(
            nn.Linear(emb_size * 2, emb_size),
            nn.ReLU(),
        )
        self.lstm = nn.LSTM(emb_size, emb_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(emb_size, num_c)

    def forward(self, q, r, rt=None, att=None, q_next=None):
        qe = self.q_emb(q)
        re = self.r_emb(r.long())
        h = self.ffn(torch.cat([qe, re], dim=-1))
        h, _ = self.lstm(h)
        h = self.dropout(h)
        y = torch.sigmoid(self.out(h))
        if q_next is not None:
            return (y * F.one_hot(q_next, self.num_c).float()).sum(-1), {}
        return y, {}


class SAKT(nn.Module):
    """SAKT: Self-Attentive Knowledge Tracing (ACM 2019)"""
    def __init__(self, num_c, emb_size=64, num_heads=4, dropout=0.1):
        super().__init__()
        self.num_c = num_c
        self.q_emb = nn.Embedding(num_c, emb_size)
        self.interaction_emb = nn.Embedding(num_c * 2, emb_size)
        self.attn = nn.MultiheadAttention(emb_size, num_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(emb_size, emb_size),
            nn.ReLU(),
            nn.Linear(emb_size, emb_size),
        )
        self.ln1 = nn.LayerNorm(emb_size)
        self.ln2 = nn.LayerNorm(emb_size)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(emb_size, num_c)

    def forward(self, q, r, rt=None, att=None, q_next=None):
        B, T = q.shape
        # Query: current question
        qe = self.q_emb(q)  # (B, T, E)
        # Key/Value: past interactions
        x = q + self.num_c * r.long()
        kv = self.interaction_emb(x)  # (B, T, E)
        # Causal mask
        mask = torch.triu(torch.ones(T, T, device=q.device), diagonal=1).bool()
        # Self-attention
        attn_out, _ = self.attn(qe, kv, kv, attn_mask=mask)
        h = self.ln1(qe + self.dropout(attn_out))
        h = self.ln2(h + self.dropout(self.ffn(h)))
        h = self.dropout(h)
        y = torch.sigmoid(self.out(h))
        if q_next is not None:
            return (y * F.one_hot(q_next, self.num_c).float()).sum(-1), {}
        return y, {}


class AKT(nn.Module):
    """AKT: Attention-based Knowledge Tracing (CVPR 2020)
    Context-aware attention with Rasch embedding
    """
    def __init__(self, num_c, emb_size=64, num_heads=4, dropout=0.1):
        super().__init__()
        self.num_c = num_c
        self.q_emb = nn.Embedding(num_c, emb_size)
        self.r_emb = nn.Embedding(2, emb_size)
        self.interaction_emb = nn.Embedding(num_c * 2, emb_size)
        # Context-aware attention
        self.attn = nn.MultiheadAttention(emb_size, num_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(emb_size, emb_size * 4),
            nn.GELU(),
            nn.Linear(emb_size * 4, emb_size),
        )
        self.ln1 = nn.LayerNorm(emb_size)
        self.ln2 = nn.LayerNorm(emb_size)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(emb_size, num_c)

    def forward(self, q, r, rt=None, att=None, q_next=None):
        B, T = q.shape
        # Rasch-style: question embedding + response embedding
        qe = self.q_emb(q)  # (B, T, E)
        re = self.r_emb(r.long())  # (B, T, E)
        # Interaction as context
        x = q + self.num_c * r.long()
        kv = self.interaction_emb(x)  # (B, T, E)
        # Query: question + response embedding
        query = qe + re  # (B, T, E)
        # Causal mask
        mask = torch.triu(torch.ones(T, T, device=q.device), diagonal=1).bool()
        # Attention
        attn_out, _ = self.attn(query, kv, kv, attn_mask=mask)
        h = self.ln1(query + self.dropout(attn_out))
        h = self.ln2(h + self.dropout(self.ffn(h)))
        h = self.dropout(h)
        y = torch.sigmoid(self.out(h))
        if q_next is not None:
            return (y * F.one_hot(q_next, self.num_c).float()).sum(-1), {}
        return y, {}


class LPKT(nn.Module):
    """LPKT: Learning Process-aware Knowledge Tracing (LAKS 2021)
    Incorporates response time and attempt count
    """
    def __init__(self, num_c, emb_size=64, max_attempts=10, dropout=0.1):
        super().__init__()
        self.num_c = num_c
        self.q_emb = nn.Embedding(num_c, emb_size)
        self.r_emb = nn.Embedding(2, emb_size)
        self.rt_proj = nn.Linear(1, emb_size)
        self.att_emb = nn.Embedding(max_attempts + 1, emb_size // 4)
        fusion_dim = emb_size * 3 + emb_size // 4
        self.gate = nn.Sequential(
            nn.Linear(fusion_dim, emb_size),
            nn.Sigmoid(),
        )
        self.candidate = nn.Sequential(
            nn.Linear(fusion_dim, emb_size),
            nn.Tanh(),
        )
        self.lstm = nn.LSTM(emb_size, emb_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(emb_size, num_c)
        self.rt_predictor = nn.Linear(emb_size, 1)

    def forward(self, q, r, rt, att, q_next=None):
        qe = self.q_emb(q)
        re = self.r_emb(r.long())
        rte = self.rt_proj(rt.unsqueeze(-1))
        ate = self.att_emb(att)
        concat = torch.cat([qe, re, rte, ate], dim=-1)
        gate = self.gate(concat)
        cand = self.candidate(concat)
        h = gate * cand
        h, _ = self.lstm(h)
        h = self.dropout(h)
        y = torch.sigmoid(self.out(h))
        rt_pred = self.rt_predictor(h).squeeze(-1)
        if q_next is not None:
            return (y * F.one_hot(q_next, self.num_c).float()).sum(-1), {"rt_pred": rt_pred, "rt_true": rt}
        return y, {"rt_pred": rt_pred, "rt_true": rt}


class GKT(nn.Module):
    """GKT: Graph-based Knowledge Tracing (WWW 2019)
    Uses skill adjacency graph for knowledge state modeling
    """
    def __init__(self, num_c, emb_size=64, dropout=0.1):
        super().__init__()
        self.num_c = num_c
        self.emb_size = emb_size
        self.q_emb = nn.Embedding(num_c, emb_size)
        self.interaction_emb = nn.Embedding(num_c * 2, emb_size)
        # Graph convolution layers
        self.gcn1 = nn.Linear(emb_size, emb_size)
        self.gcn2 = nn.Linear(emb_size, emb_size)
        # GRU for temporal modeling
        self.gru = nn.GRU(emb_size, emb_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(emb_size, num_c)

    def forward(self, q, r, rt=None, att=None, q_next=None, adj=None):
        B, T = q.shape
        x = q + self.num_c * r.long()
        h = self.interaction_emb(x)  # (B, T, E)

        if adj is not None:
            # adj: (num_c, num_c) skill adjacency matrix
            # Normalize adjacency: A_hat = D^{-1/2} (A + I) D^{-1/2}
            adj_hat = adj + torch.eye(self.num_c, device=adj.device)
            deg = adj_hat.sum(dim=-1, keepdim=True).clamp(min=1)
            adj_norm = adj_hat / deg.sqrt()
            adj_norm = adj_norm / deg.sqrt().T
            # Graph convolution: for each timestep, convolve over skills
            # But we have sequence of (q, r) pairs, not full skill vectors
            # Simplified: use interaction embeddings directly
            h = F.relu(self.gcn1(h))
            h = F.relu(self.gcn2(h))

        h, _ = self.gru(h)
        h = self.dropout(h)
        y = torch.sigmoid(self.out(h))
        if q_next is not None:
            return (y * F.one_hot(q_next, self.num_c).float()).sum(-1), {}
        return y, {}


class MambaBlock(nn.Module):
    """Simplified Mamba/SSM block using pure PyTorch"""
    def __init__(self, d_model, d_state=16, expand=2):
        super().__init__()
        d_inner = d_model * expand
        self.in_proj = nn.Linear(d_model, d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(d_inner, d_inner, kernel_size=4, padding=3, groups=d_inner)
        # SSM parameters
        self.x_proj = nn.Linear(d_inner, d_state * 2 + 1, bias=False)
        self.dt_proj = nn.Linear(1, d_inner, bias=True)
        # A parameter (log-space for stability)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).expand(d_inner, -1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(d_inner))
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)

    def forward(self, x):
        """x: (B, T, D)"""
        B, T, D = x.shape
        xz = self.in_proj(x)  # (B, T, 2*d_inner)
        x_ssm, z = xz.chunk(2, dim=-1)

        # Conv1d
        x_conv = x_ssm.transpose(1, 2)  # (B, d_inner, T)
        x_conv = self.conv1d(x_conv)[:, :, :T].transpose(1, 2)  # (B, T, d_inner)
        x_conv = F.silu(x_conv)

        # SSM selective scan
        d_inner = x_conv.shape[-1]
        d_state = self.A_log.shape[-1]

        # Project to get B, C, dt
        x_proj_out = self.x_proj(x_conv)  # (B, T, 2*d_state+1)
        B_param = x_proj_out[..., :d_state]  # (B, T, d_state)
        C_param = x_proj_out[..., d_state:2*d_state]  # (B, T, d_state)
        dt = F.softplus(self.dt_proj(x_proj_out[..., 2*d_state:]))  # (B, T, d_inner)

        # Discretize A
        A = -torch.exp(self.A_log)  # (d_inner, d_state)

        # Selective scan (sequential for simplicity)
        h = torch.zeros(B, d_inner, d_state, device=x.device)
        ys = []
        for t in range(T):
            # Discretize: A_bar = exp(A * dt)
            dt_t = dt[:, t].unsqueeze(-1)  # (B, d_inner, 1)
            A_bar = torch.exp(A.unsqueeze(0) * dt_t)  # (B, d_inner, d_state)
            B_t = B_param[:, t].unsqueeze(1)  # (B, 1, d_state)
            # Update state: h = A_bar * h + B_t * x_t
            x_t = x_conv[:, t].unsqueeze(-1)  # (B, d_inner, 1)
            h = A_bar * h + B_t * x_t
            # Output: y = C_t * h
            C_t = C_param[:, t].unsqueeze(1)  # (B, 1, d_state)
            y_t = (h * C_t).sum(-1)  # (B, d_inner)
            y_t = y_t + self.D * x_conv[:, t]
            ys.append(y_t)

        y = torch.stack(ys, dim=1)  # (B, T, d_inner)
        y = y * F.silu(z)  # gating
        return self.out_proj(y)


class Mamba4KT(nn.Module):
    """Mamba4KT: Mamba-based Knowledge Tracing
    Uses selective state space model instead of LSTM/attention
    """
    def __init__(self, num_c, emb_size=64, d_state=16, dropout=0.1):
        super().__init__()
        self.num_c = num_c
        self.interaction_emb = nn.Embedding(num_c * 2, emb_size)
        self.mamba = MambaBlock(emb_size, d_state=d_state)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(emb_size, num_c)

    def forward(self, q, r, rt=None, att=None, q_next=None):
        x = q + self.num_c * r.long()
        h = self.interaction_emb(x)
        h = self.mamba(h)
        h = self.dropout(h)
        y = torch.sigmoid(self.out(h))
        if q_next is not None:
            return (y * F.one_hot(q_next, self.num_c).float()).sum(-1), {}
        return y, {}


class MS_KT_RT(nn.Module):
    """消融: 只加条件 RT 编码"""
    def __init__(self, num_c, emb_size=64, dropout=0.1):
        super().__init__()
        self.num_c = num_c
        self.interaction_emb = nn.Embedding(num_c * 2, emb_size)
        self.rt_encoder = nn.Sequential(
            nn.Linear(2, emb_size // 2),
            nn.ReLU(),
            nn.Linear(emb_size // 2, emb_size),
        )
        self.fusion = nn.Linear(emb_size + emb_size, emb_size)
        self.lstm = nn.LSTM(emb_size, emb_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(emb_size, num_c)
        self.rt_predictor = nn.Linear(emb_size, 1)

    def forward(self, q, r, rt, att=None, q_next=None):
        x = q + self.num_c * r.long()
        h_int = self.interaction_emb(x)
        rt_input = torch.cat([rt.unsqueeze(-1), r.unsqueeze(-1)], dim=-1)
        h_rt = self.rt_encoder(rt_input)
        h = self.fusion(torch.cat([h_int, h_rt], dim=-1))
        h, _ = self.lstm(h)
        h = self.dropout(h)
        y = torch.sigmoid(self.out(h))
        rt_pred = self.rt_predictor(h).squeeze(-1)
        if q_next is not None:
            pred = (y * F.one_hot(q_next, self.num_c).float()).sum(-1)
            return pred, {"rt_pred": rt_pred, "rt_true": rt}
        return y, {"rt_pred": rt_pred, "rt_true": rt}


class MS_KT_Att(nn.Module):
    """消融: 只加尝试次数"""
    def __init__(self, num_c, emb_size=64, max_attempts=10, dropout=0.1):
        super().__init__()
        self.num_c = num_c
        self.interaction_emb = nn.Embedding(num_c * 2, emb_size)
        self.att_emb = nn.Embedding(max_attempts + 1, emb_size // 4)
        self.fusion = nn.Linear(emb_size + emb_size // 4, emb_size)
        self.lstm = nn.LSTM(emb_size, emb_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(emb_size, num_c)

    def forward(self, q, r, rt=None, att=None, q_next=None):
        x = q + self.num_c * r.long()
        h_int = self.interaction_emb(x)
        h_att = self.att_emb(att)
        h = self.fusion(torch.cat([h_int, h_att], dim=-1))
        h, _ = self.lstm(h)
        h = self.dropout(h)
        y = torch.sigmoid(self.out(h))
        if q_next is not None:
            pred = (y * F.one_hot(q_next, self.num_c).float()).sum(-1)
            return pred, {}
        return y, {}
