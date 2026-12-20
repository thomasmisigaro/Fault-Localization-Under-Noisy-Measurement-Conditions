from pathlib import Path
import json
import math
import numpy as np
import pandas as pd
import networkx as nx
import torch
import torch.nn as nn
import torch.nn.functional as F

N_NODES = 25
FEATURES = ["pre_voltage", "post_voltage", "delta_voltage", "pre_current", "post_current", "delta_current"]

# Small radial distribution-network topology for the classroom prototype.
EDGES = [
    (0,1),(1,2),(2,3),(3,4),(2,5),(5,6),(6,7),(5,8),(8,9),
    (1,10),(10,11),(11,12),(12,13),(10,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),(18,21),(21,22),(22,23),(22,24)
]

def graph():
    g = nx.Graph()
    g.add_nodes_from(range(N_NODES))
    g.add_edges_from(EDGES)
    return g

def adjacency_normalized():
    g = graph()
    A = nx.to_numpy_array(g, nodelist=list(range(N_NODES)), dtype=np.float32)
    A = A + np.eye(N_NODES, dtype=np.float32)
    d = A.sum(axis=1)
    D = np.diag(1.0 / np.sqrt(np.maximum(d, 1e-8)))
    return (D @ A @ D).astype(np.float32)

A_NORM = adjacency_normalized()

def base_measurements(seed=0):
    rng = np.random.default_rng(seed)
    g = graph()
    depths = np.array([nx.shortest_path_length(g, 0, i) for i in range(N_NODES)], dtype=float)
    pre_v = 1.0 - 0.0035 * depths + rng.normal(0, 0.0015, N_NODES)
    pre_i = 0.18 + 0.025 * (depths.max() - depths) + rng.normal(0, 0.008, N_NODES)
    return pre_v, np.clip(pre_i, 0.05, None)

def make_scenario(fault_node=None, noise_pct=0.0, seed=0):
    rng = np.random.default_rng(seed)
    g = graph()
    if fault_node is None:
        fault_node = int(rng.integers(1, N_NODES))
    pre_v, pre_i = base_measurements(seed + 17)
    dist = np.array([nx.shortest_path_length(g, fault_node, i) for i in range(N_NODES)], dtype=float)

    # Voltage depression is strongest at the fault and fades with graph distance.
    severity = float(rng.uniform(0.16, 0.36))
    voltage_drop = severity * np.exp(-0.68 * dist)
    post_v = pre_v - voltage_drop + rng.normal(0, 0.002, N_NODES)

    # Current increases most strongly along source-to-fault path and near the fault.
    path = set(nx.shortest_path(g, 0, fault_node))
    current_bump = 0.08 * np.exp(-0.60 * dist)
    for n in path:
        current_bump[n] += 0.10 + 0.015 * (len(path) - nx.shortest_path_length(g, 0, n))
    post_i = pre_i + current_bump + rng.normal(0, 0.004, N_NODES)

    # Measurement noise is applied to post-fault sensor readings.
    sigma = max(float(noise_pct), 0.0) / 100.0
    if sigma > 0:
        post_v = post_v + rng.normal(0, sigma * 0.22, N_NODES)
        post_i = post_i + rng.normal(0, sigma * 0.45, N_NODES)

    delta_v = post_v - pre_v
    delta_i = post_i - pre_i
    X = np.column_stack([pre_v, post_v, delta_v, pre_i, post_i, delta_i]).astype(np.float32)
    return X, int(fault_node)

def generate_dataset_csv(path, scenarios=1200, seed=42):
    rows = []
    rng = np.random.default_rng(seed)
    sid = 0
    # Mostly clean + a modest amount of noisy data, useful for demonstrating robust training.
    levels = [0]
    for _ in range(scenarios):
        fault = int(rng.integers(1, N_NODES))
        noise = float(rng.choice(levels))
        X, y = make_scenario(fault, noise, seed=int(rng.integers(1, 10_000_000)))
        for node in range(N_NODES):
            rows.append({
                "scenario_id": sid,
                "node_id": node,
                "true_fault_node": y,
                "noise_pct": noise,
                "pre_voltage": float(X[node,0]),
                "post_voltage": float(X[node,1]),
                "delta_voltage": float(X[node,2]),
                "pre_current": float(X[node,3]),
                "post_current": float(X[node,4]),
                "delta_current": float(X[node,5]),
            })
        sid += 1
    pd.DataFrame(rows).to_csv(path, index=False)

def load_scenarios_from_csv(path):
    df = pd.read_csv(path)
    req = ["scenario_id","node_id","true_fault_node"] + FEATURES
    miss = [c for c in req if c not in df.columns]
    if miss: raise ValueError("Missing columns: " + ", ".join(miss))
    scenarios=[]; labels=[]
    for sid, part in df.groupby("scenario_id", sort=True):
        part = part.sort_values("node_id")
        if len(part) != N_NODES: continue
        X = part[FEATURES].astype(float).to_numpy(np.float32)
        scenarios.append(X)
        labels.append(int(part["true_fault_node"].iloc[0]))
    if not scenarios: raise ValueError("No complete 25-node scenarios found.")
    return np.stack(scenarios), np.array(labels, dtype=np.int64)

class SimpleGCN(nn.Module):
    def __init__(self, in_dim=6, hidden=32):
        super().__init__()
        self.w1 = nn.Linear(in_dim, hidden)
        self.w2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 1)
    def forward(self, x, a):
        # x: [B,N,F], a: [N,N]
        h = torch.matmul(a, x)
        h = F.relu(self.w1(h))
        h = torch.matmul(a, h)
        h = F.relu(self.w2(h))
        return self.out(h).squeeze(-1)  # [B,N]

def standardize_fit(X):
    mean = X.mean(axis=(0,1), keepdims=True)
    std = X.std(axis=(0,1), keepdims=True) + 1e-6
    return mean.astype(np.float32), std.astype(np.float32)

def standardize(X, mean, std):
    return ((X - mean) / std).astype(np.float32)

def train_gcn(X, y, noise_aware=True, epochs=55, seed=42):
    torch.manual_seed(seed); np.random.seed(seed)
    n=len(X); idx=np.arange(n); np.random.shuffle(idx)
    split=int(n*0.80); tr=idx[:split]; va=idx[split:]
    Xtr=X[tr].copy(); ytr=y[tr].copy(); Xva=X[va].copy(); yva=y[va].copy()
    mean,std=standardize_fit(Xtr)
    Xtr=standardize(Xtr,mean,std); Xva=standardize(Xva,mean,std)
    model=SimpleGCN(in_dim=X.shape[2], hidden=32)
    opt=torch.optim.Adam(model.parameters(), lr=0.008, weight_decay=1e-4)
    A=torch.tensor(A_NORM, dtype=torch.float32)
    best=None; best_acc=-1; history=[]
    batch=64
    rng=np.random.default_rng(seed+9)
    for ep in range(epochs):
        model.train(); order=rng.permutation(len(Xtr)); total=0.0
        for s in range(0,len(order),batch):
            ids=order[s:s+batch]
            xb=Xtr[ids].copy()
            if noise_aware:
                # Extra training-time sensor disturbance to improve robustness.
                level=float(rng.uniform(0.0,0.55))
                xb[:,:,1] += rng.normal(0, level, xb[:,:,1].shape).astype(np.float32)
                xb[:,:,2] += rng.normal(0, level, xb[:,:,2].shape).astype(np.float32)
                xb[:,:,4] += rng.normal(0, level, xb[:,:,4].shape).astype(np.float32)
                xb[:,:,5] += rng.normal(0, level, xb[:,:,5].shape).astype(np.float32)
            xt=torch.tensor(xb,dtype=torch.float32); yt=torch.tensor(ytr[ids],dtype=torch.long)
            opt.zero_grad(); logits=model(xt,A); loss=F.cross_entropy(logits,yt); loss.backward(); opt.step()
            total += float(loss.item())*len(ids)
        model.eval()
        with torch.no_grad():
            v=model(torch.tensor(Xva,dtype=torch.float32),A)
            pred=v.argmax(1).numpy(); acc=float((pred==yva).mean())
        history.append({"epoch":ep+1,"loss":total/len(Xtr),"val_accuracy":acc})
        if acc>best_acc:
            best_acc=acc
            best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best)
    return model, mean, std, history, best_acc

def save_bundle(path, robust_model, clean_model, mean_r, std_r, mean_c, std_c, meta):
    torch.save({
        "robust_state": robust_model.state_dict(),
        "clean_state": clean_model.state_dict(),
        "mean_r": mean_r, "std_r": std_r, "mean_c": mean_c, "std_c": std_c,
        "meta": meta
    }, path)

def load_bundle(path):
    b=torch.load(path, map_location="cpu", weights_only=False)
    r=SimpleGCN(); r.load_state_dict(b["robust_state"]); r.eval()
    c=SimpleGCN(); c.load_state_dict(b["clean_state"]); c.eval()
    return {**b,"robust_model":r,"clean_model":c}

def predict(model, X, mean, std):
    Xs=standardize(X[None,:,:],mean,std)
    A=torch.tensor(A_NORM,dtype=torch.float32)
    with torch.no_grad():
        logits=model(torch.tensor(Xs,dtype=torch.float32),A)[0]
        probs=torch.softmax(logits,dim=0).numpy()
    order=np.argsort(probs)[::-1]
    return int(order[0]), probs, order

def graph_distance(a,b):
    return int(nx.shortest_path_length(graph(), int(a), int(b)))

def evaluate_noise_curve(bundle, levels=(0,2,5,8,12,16,20), scenarios_per_level=100, seed=100):
    rng=np.random.default_rng(seed); out=[]
    for level in levels:
        good_r=good_c=0; dist_r=dist_c=0
        for _ in range(scenarios_per_level):
            fault=int(rng.integers(1,N_NODES)); X,y=make_scenario(fault,level,int(rng.integers(1,9_000_000)))
            pr,_,_=predict(bundle["robust_model"],X,bundle["mean_r"],bundle["std_r"])
            pc,_,_=predict(bundle["clean_model"],X,bundle["mean_c"],bundle["std_c"])
            good_r += int(pr==y); good_c += int(pc==y)
            dist_r += graph_distance(pr,y); dist_c += graph_distance(pc,y)
        out.append({"noise":float(level),"robust_accuracy":good_r/scenarios_per_level,"clean_accuracy":good_c/scenarios_per_level,
                    "robust_distance":dist_r/scenarios_per_level,"clean_distance":dist_c/scenarios_per_level})
    return out
