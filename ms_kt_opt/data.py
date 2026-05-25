"""数据加载 — 支持正确性 + 作答时间 + 尝试次数 三信号"""
import os, csv
import torch
import numpy as np
from torch.utils.data import Dataset


def load_ques_skill_map(dataset_dir):
    mapping = {}
    with open(os.path.join(dataset_dir, "graph", "ques_skill.csv")) as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            mapping[int(row[0])] = int(row[1])
    return mapping


def load_6line_data(filepath):
    data = []
    with open(filepath) as f:
        lines = [l.strip() for l in f if l.strip()]
    i = 0
    while i < len(lines):
        n = int(lines[i])
        qseq = [int(x) for x in lines[i+1].split(",")][:n]
        rtseq = [float(x) for x in lines[i+4].split(",")][:n]
        rseq = [int(float(x)) for x in lines[i+5].split(",")][:n]
        attseq = [int(float(x)) for x in lines[i+3].split(",")][:n]
        data.append({"qseq": qseq, "rseq": rseq, "rtseq": rtseq, "attseq": attseq})
        i += 6
    return data


def normalize_rt(rtseq, max_rt=600):
    """log 归一化作答时间"""
    rt = np.array(rtseq, dtype=np.float32)
    rt = np.clip(rt, 0, max_rt)
    return np.log1p(rt) / np.log1p(max_rt)


class KTDataset(Dataset):
    def __init__(self, data, num_c, maxlen=200, qs_map=None):
        self.cseqs, self.rseqs, self.rtseqs, self.attseqs = [], [], [], []
        self.cseqs_shifted, self.rseqs_shifted = [], []
        self.smasks = []
        for u in data:
            cseq = [qs_map.get(q, 0) for q in u["qseq"]] if qs_map else u["qseq"]
            rseq = u["rseq"]
            rtseq = normalize_rt(u["rtseq"])
            attseq = [min(a, 10) for a in u["attseq"]]  # cap at 10
            sl = min(len(cseq), maxlen)
            cseq, rseq, rtseq, attseq = cseq[:sl], rseq[:sl], rtseq[:sl], attseq[:sl]
            cs, rs = cseq[1:], rseq[1:]
            cseq, rseq, rtseq, attseq = cseq[:-1], rseq[:-1], rtseq[:-1], attseq[:-1]
            sl = len(cseq)
            pad = maxlen - sl
            self.cseqs.append([0]*pad + cseq)
            self.rseqs.append([0]*pad + rseq)
            self.rtseqs.append([0.0]*pad + list(rtseq))
            self.attseqs.append([0]*pad + attseq)
            self.cseqs_shifted.append([0]*pad + cs)
            self.rseqs_shifted.append([0]*pad + rs)
            self.smasks.append([False]*pad + [True]*sl)
        self.cseqs = torch.tensor(self.cseqs, dtype=torch.long)
        self.rseqs = torch.tensor(self.rseqs, dtype=torch.float32)
        self.rtseqs = torch.tensor(self.rtseqs, dtype=torch.float32)
        self.attseqs = torch.tensor(self.attseqs, dtype=torch.long)
        self.cseqs_shifted = torch.tensor(self.cseqs_shifted, dtype=torch.long)
        self.rseqs_shifted = torch.tensor(self.rseqs_shifted, dtype=torch.float32)
        self.smasks = torch.tensor(self.smasks, dtype=torch.bool)

    def __len__(self):
        return len(self.cseqs)

    def __getitem__(self, i):
        return {
            "cseqs": self.cseqs[i], "rseqs": self.rseqs[i],
            "rtseqs": self.rtseqs[i], "attseqs": self.attseqs[i],
            "shft_cseqs": self.cseqs_shifted[i], "shft_rseqs": self.rseqs_shifted[i],
            "smasks": self.smasks[i],
        }


def load_dataset(dataset_name, maxlen=200):
    base = os.path.join(os.path.dirname(os.path.dirname(__file__)), "Datasets", dataset_name)
    qs_map = load_ques_skill_map(base)
    num_c = max(qs_map.values()) + 1
    train_data = load_6line_data(os.path.join(base, "train_test", "train_all_feature.txt"))
    test_data = load_6line_data(os.path.join(base, "train_test", "test_all_feature.txt"))
    train_ds = KTDataset(train_data, num_c, maxlen, qs_map)
    test_ds = KTDataset(test_data, num_c, maxlen, qs_map)
    return train_ds, test_ds, num_c


def build_skill_adjacency(dataset_dir, num_c):
    """Build skill adjacency matrix from ques_skill.csv.
    Two skills are connected if they share a question.
    Returns: (num_c, num_c) float tensor
    """
    qs_map = load_ques_skill_map(dataset_dir)
    # Build skill co-occurrence: questions that map to same skill
    skill_questions = {}
    for q, s in qs_map.items():
        skill_questions.setdefault(s, set()).add(q)
    # Adjacency: skills connected if they share questions (not applicable here)
    # Instead: use hierarchy if available, or just self-loops + co-occurrence
    # Simple approach: self-loops only (each skill connected to itself)
    adj = torch.eye(num_c)
    # Try to load hierarchy for additional edges
    hier_path = os.path.join(dataset_dir, "graph", "ques_hierarchy.csv")
    if os.path.exists(hier_path):
        hier_map = {}
        with open(hier_path) as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                hier_map[int(row[0])] = int(row[1])
        # Connect skills that share hierarchy
        hier_skills = {}
        for q, h in hier_map.items():
            s = qs_map.get(q, 0)
            hier_skills.setdefault(h, set()).add(s)
        for h, skills in hier_skills.items():
            skills = list(skills)
            for i in range(len(skills)):
                for j in range(i + 1, len(skills)):
                    adj[skills[i], skills[j]] = 1.0
                    adj[skills[j], skills[i]] = 1.0
    return adj


def load_dataset_5fold(dataset_name, maxlen=200, seed=42):
    """Load dataset and split into 5 folds (user-stratified).
    Returns: list of (train_ds, test_ds, num_c, adj) for each fold
    """
    base = os.path.join(os.path.dirname(os.path.dirname(__file__)), "Datasets", dataset_name)
    qs_map = load_ques_skill_map(base)
    num_c = max(qs_map.values()) + 1

    # Load all data
    train_data = load_6line_data(os.path.join(base, "train_test", "train_all_feature.txt"))
    test_data = load_6line_data(os.path.join(base, "train_test", "test_all_feature.txt"))
    all_data = train_data + test_data

    # Build adjacency matrix for GKT
    adj = build_skill_adjacency(base, num_c)

    # User-stratified 5-fold: split users into 5 groups
    np.random.seed(seed)
    n = len(all_data)
    indices = np.random.permutation(n)
    fold_size = n // 5
    folds = []
    for i in range(5):
        start = i * fold_size
        end = start + fold_size if i < 4 else n
        folds.append(indices[start:end])

    results = []
    for i in range(5):
        test_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(5) if j != i])
        train_data_fold = [all_data[idx] for idx in train_idx]
        test_data_fold = [all_data[idx] for idx in test_idx]
        train_ds = KTDataset(train_data_fold, num_c, maxlen, qs_map)
        test_ds = KTDataset(test_data_fold, num_c, maxlen, qs_map)
        results.append((train_ds, test_ds, num_c, adj))

    return results
