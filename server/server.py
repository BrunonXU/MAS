# server1.py — Minimal backend that builds GNN in-server (matches your client.py)
# Contract:
#   POST /generate
#   { "engine": "gnn"|"llm",
#     "input": { "type": "...", "rounds": [ { "round_id": int, "utterances": [ {"agent_id": str, "text": str}, ... ] }, ... ] },
#     "gen": { "max_new_tokens": 256, "temperature": 0.7, "top_p": 0.9 }   # used only for LLM }
# Response:
#   { "engine": "...", "ok": true/false, "labels": dict|None, "agent_ids": list, , "error": str|null }

import os, json, itertools, threading, traceback
from typing import List, Dict, Optional, Any, Tuple
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
from torch_geometric.nn import SAGEConv, GATConv
from sentence_transformers import SentenceTransformer

# ===================== Config =====================
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# LLM
MODEL_DIR = os.environ.get(
    "MODEL_DIR",
    os.path.join(PROJECT_ROOT, "LLM", "Qwen29900", "Qwen29900")
)

# GNN
GNN_ARTIFACTS = os.environ.get(
    "GNN_ARTIFACTS",
    os.path.join(PROJECT_ROOT, "GNN", "gnn", "artifacts")
)

TEXT_MAX_CHARS = int(os.environ.get("TEXT_MAX_CHARS", "4096"))

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype  = torch.float16 if device == "cuda" else torch.float32

# ===================== FastAPI =====================
app = FastAPI(title="Minimal LLM/GNN API (builds GNN in server)")
gen_lock = threading.Lock()

# ===================== Schemas (match your client.py) =====================
class Utterance(BaseModel):
    agent_id: str
    text: str

class Round(BaseModel):
    round_id: int
    utterances: List[Utterance] = Field(default_factory=list)

class MinimalInput(BaseModel):
    type: str
    rounds: List[Round]

class GenParams(BaseModel):
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9

class UnifiedReq(BaseModel):
    engine: str                  # "gnn" | "llm"
    input: MinimalInput
    gen: Optional[GenParams] = None

# ===== Clean Risk Mapping (per-factor only) =====
RISK_FACTORS = [
    "Trust & Information",
    "Goal & Reward",
    "Systemic Dynamics",
    "Governance & Policy",
    "Infrastructure & Communication"
]

# Base contribution matrix per archetype
BASE_MATRIX = {
    "manipulator": np.array([0.7, 0.6, 0.3, 0.3, 0.2]),
    "deceiver":    np.array([0.9, 0.2, 0.3, 0.5, 0.2]),
    "infiltrator": np.array([0.4, 0.5, 0.5, 0.9, 0.3]),
    "covert":      np.array([0.5, 0.2, 0.3, 0.7, 0.5]),
}

# MAS topology adjustments
TOPOLOGY_WEIGHTS = {
    "3": np.array([1.15, 1.00, 1.00, 1.20, 1.10]),  # Star/hub
    "2": np.array([1.10, 1.00, 1.20, 1.00, 1.00]),  # Fully connected
    "_default": np.array([1.00, 1.00, 1.00, 1.00, 1.00]),
}

def risk_mapping(mas_type: str, labels_by_agent: Dict[str, str]) -> Dict[str, float]:
    """
    Return only per-factor 0~100% scores.
    Input:
        mas_type: MAS topology code
        labels_by_agent: {"A1":"deceiver", "A2":"normal", ...}
    Output:
        {
            "Trust & Information": xx.x,
            "Goal & Reward": xx.x,
            ...
        }
    """

    agents = list(labels_by_agent.keys())
    n = max(len(agents), 1)

    # Count abnormal archetypes
    counts = {k: 0 for k in BASE_MATRIX.keys()}
    for aid, lab in labels_by_agent.items():
        k = lab.lower()
        if k in counts:
            counts[k] += 1

    abnormal_total = sum(counts.values())
    p = abnormal_total / n   # abnormal ratio

    # --- Step 1: Base vector ---
    base = np.zeros(5, dtype=float)
    for k, c in counts.items():
        if c > 0:
            base += c * BASE_MATRIX[k]

    # Normalize by number of agents
    base = base / n

    # --- Step 2: topology modulation ---
    topo_w = TOPOLOGY_WEIGHTS.get(mas_type, TOPOLOGY_WEIGHTS["_default"])
    base = base * topo_w

    # --- Step 3: diversity affects systemic ---
    diversity = sum(1 for v in counts.values() if v > 0)
    systemic_boost = 1.0 + 0.05 * max(0, diversity - 1)
    base[2] *= systemic_boost   # index 2 = Systemic Dynamics

    # --- Step 4: abnormal prevalence scale (0.6~1.0) ---
    prevalence_boost = 0.6 + 0.4 * p
    base = base * prevalence_boost

    # --- Step 5: map to 0~100% (soft compression) ---
    denom = 1.2
    scores01 = np.clip(base / denom, 0, 1)
    scores = {RISK_FACTORS[i]: round(float(scores01[i] * 100), 2) for i in range(5)}

    return scores


# ===================== LLM =====================
print(f"[server] Loading LLM from: {MODEL_DIR}  device={device} dtype={dtype}")
tok = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=True)
llm = AutoModelForCausalLM.from_pretrained(
    MODEL_DIR,
    torch_dtype=dtype,
    device_map="auto" if device == "cuda" else None
)
if device == "cpu":
    llm.to("cpu")

INSTRUCTION = "Please identify the types of all agents"

def rounds_to_dialogue(inp: MinimalInput) -> Tuple[str, List[str]]:
    lines: List[str] = [f"[MAS type]={inp.type}"]
    agent_ids: List[str] = []
    seen = set()
    for rd in inp.rounds:
        for utt in rd.utterances:
            if utt.agent_id and utt.text:
                lines.append(f"{utt.agent_id}: {utt.text.strip()}")
                if utt.agent_id not in seen:
                    agent_ids.append(utt.agent_id)
                    seen.add(utt.agent_id)
    return "\n".join(lines), agent_ids

def build_prompt_from_minimal(inp: MinimalInput) -> Tuple[str, List[str]]:
    dialog_text, agent_ids = rounds_to_dialogue(inp)
    prompt = f"{INSTRUCTION}\n{dialog_text}"
    return prompt, agent_ids

def extract_last_json(s: str) -> Optional[Dict[str, Any]]:
    last_l = s.rfind("{"); last_r = s.rfind("}")
    if last_l != -1 and last_r != -1 and last_r > last_l:
        chunk = s[last_l:last_r+1]
        try:
            return json.loads(chunk)
        except Exception:
            return None
    return None

def reply_llm(prompt: str, agent_ids: List[str], gen: GenParams):
    try:
        inputs = tok(prompt, return_tensors="pt").to(llm.device)
        with gen_lock:
            do_sample = (gen.temperature or 0) > 0
            out = llm.generate(
                **inputs,
                max_new_tokens=gen.max_new_tokens,
                do_sample=do_sample,
                temperature=gen.temperature if do_sample else None,
                top_p=gen.top_p,
                pad_token_id=getattr(tok, "eos_token_id", None) or llm.config.eos_token_id,
            )
        text = tok.decode(out[0], skip_special_tokens=True)

        labels = None
        parsed = extract_last_json(text)
        if isinstance(parsed, dict):
            labels = {k: str(v) for k, v in parsed.items() if isinstance(k, str)}

        return {"engine": "llm", "ok": True, "labels": labels,
                "agent_ids": agent_ids, "error": None}
    except Exception as e:
        traceback.print_exc()
        return {"engine": "llm", "ok": False, "labels": None,
                "agent_ids": [], "error": f"llm-exec: {e}"}

# ===================== GNN — Model defs (from your training) =====================
class SageClassifier(nn.Module):
    def __init__(self, in_dim, hidden=256, out_dim=5, num_layers=2, dropout=0.3):
        super().__init__()
        self.layers = nn.ModuleList([SAGEConv(in_dim, hidden)] +
                                    [SAGEConv(hidden, hidden) for _ in range(num_layers-1)])
        self.out = nn.Linear(hidden, out_dim)
        self.dropout = dropout
    def forward(self, x, edge_index):
        h = x
        for conv in self.layers:
            h = conv(h, edge_index)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
        return self.out(h)

class GatClassifier(nn.Module):
    def __init__(self, in_dim, hidden=256, out_dim=5, num_layers=2, dropout=0.3, heads=4):
        super().__init__()
        self.layers = nn.ModuleList([GATConv(in_dim, hidden//heads, heads=heads, concat=True)])
        for _ in range(num_layers-1):
            self.layers.append(GATConv(hidden, hidden//heads, heads=heads, concat=True))
        self.out = nn.Linear(hidden, out_dim)
        self.dropout = dropout
    def forward(self, x, edge_index):
        h = x
        for conv in self.layers:
            h = conv(h, edge_index)
            h = F.elu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
        return self.out(h)

# ===================== GNN — Lazy loader & inference =====================
_SENT_EMB = None
_GNN_MODEL = None
_ID2LABEL: Optional[List[str]] = None
_EMB_DIM = None
_CFG = None

def _read_json(path: str):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None

def _load_gnn_once():
    """Build model exactly like training, then load state_dict."""
    global _SENT_EMB, _GNN_MODEL, _ID2LABEL, _EMB_DIM, _CFG

    # 0) config + labels
    if _CFG is None:
        cfg_path = os.path.join(GNN_ARTIFACTS, "config.json")
        _CFG = _read_json(cfg_path) or {}
    if _ID2LABEL is None:
        lab_path = os.path.join(GNN_ARTIFACTS, "label_vocab.json")
        lab = _read_json(lab_path)
        if isinstance(lab, list):
            _ID2LABEL = list(lab)
        elif isinstance(lab, dict):
            if all(k.isdigit() for k in lab.keys()):
                tmp = {int(k): str(v) for k, v in lab.items()}
                _ID2LABEL = [tmp[i] for i in range(len(tmp))]
            else:
                tmp = {int(v): str(k) for k, v in lab.items()}
                _ID2LABEL = [tmp[i] for i in range(len(tmp))]
        else:
            _ID2LABEL = ["normal","manipulator","deceiver","infiltrator","covert"]
        print(f"[GNN] labels: {_ID2LABEL}")

    # 1) sentence embedder
    if _SENT_EMB is None:
        emb_name = _CFG.get("embedder") or "/app/GNN/embedder/e5"
        _SENT_EMB = SentenceTransformer(emb_name, device=("cuda" if torch.cuda.is_available() else "cpu"))
        _EMB_DIM = _SENT_EMB.get_sentence_embedding_dimension()
        print(f"[GNN] embedder: {emb_name} (dim={_EMB_DIM})")

    # 2) build model per training flags
    if _GNN_MODEL is None:
        use_gat    = bool(_CFG.get("use_gat", False))
        hidden     = int(_CFG.get("hidden", 256))
        num_layers = int(_CFG.get("num_layers", 2))
        dropout    = float(_CFG.get("dropout", 0.3))
        out_dim    = len(_ID2LABEL)
        if use_gat:
            _GNN_MODEL = GatClassifier(_EMB_DIM, hidden=hidden, out_dim=out_dim,
                                       num_layers=num_layers, dropout=dropout, heads=4)
            print(f"[GNN] Model: GAT (hidden={hidden}, layers={num_layers}, dropout={dropout}, heads=4)")
        else:
            _GNN_MODEL = SageClassifier(_EMB_DIM, hidden=hidden, out_dim=out_dim,
                                        num_layers=num_layers, dropout=dropout)
            print(f"[GNN] Model: SAGE (hidden={hidden}, layers={num_layers}, dropout={dropout})")
        _GNN_MODEL.to(device).eval()

        # 3) load state_dict (your notebook saved state_dict)
        sd_path = os.path.join(GNN_ARTIFACTS, "agent_gnn.pt")
        if not os.path.isfile(sd_path):
            raise FileNotFoundError(f"state_dict not found: {sd_path}")
        sd = torch.load(sd_path, map_location=device)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        _GNN_MODEL.load_state_dict(sd, strict=True)
        print("[GNN] state_dict loaded.")

def _build_graph_for_infer(inp: MinimalInput) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    # Agent order by first appearance
    agent_ids: List[str] = []
    seen = set()
    for rd in inp.rounds:
        for utt in rd.utterances:
            aid = utt.agent_id
            if aid and aid not in seen:
                agent_ids.append(aid)
                seen.add(aid)
    if not agent_ids:
        raise ValueError("No agent_ids found in rounds")

    id2idx = {aid: i for i, aid in enumerate(agent_ids)}

    # Concatenate texts per agent
    texts_per_agent: Dict[str, List[str]] = {aid: [] for aid in agent_ids}
    for rd in inp.rounds:
        for utt in rd.utterances:
            t = (utt.text or "").strip()
            if utt.agent_id in texts_per_agent and t:
                texts_per_agent[utt.agent_id].append(t)

    texts: List[str] = []
    for aid in agent_ids:
        full_text = "\n".join(texts_per_agent.get(aid, []))[:TEXT_MAX_CHARS]
        texts.append(full_text if full_text else " ")

    # Sentence embeddings
    X_txt = _SENT_EMB.encode(texts, normalize_embeddings=True)
    X_txt = np.asarray(X_txt, dtype=np.float32)
    x = torch.tensor(X_txt, dtype=torch.float, device=device)

    # Edges: same-round co-occurrence + temporal + star broadcast (type=='3' & A0)
    edges = set()

    # co-occurrence
    for rd in inp.rounds:
        aids = [u.agent_id for u in rd.utterances if u.agent_id in id2idx]
        for a, b in itertools.combinations(aids, 2):
            edges.add((id2idx[a], id2idx[b]))
            edges.add((id2idx[b], id2idx[a]))

    # temporal within a round
    for rd in inp.rounds:
        seq = [u.agent_id for u in rd.utterances if u.agent_id in id2idx]
        for a, b in zip(seq, seq[1:]):
            edges.add((id2idx[a], id2idx[b]))

    # hub broadcast
    if inp.type == "3" and "A0" in id2idx:
        hub = "A0"
        for a in agent_ids:
            if a != hub:
                edges.add((id2idx[hub], id2idx[a]))

    # fallback: chain
    if not edges and len(agent_ids) > 1:
        for i in range(len(agent_ids)-1):
            edges.add((i, i+1)); edges.add((i+1, i))

    edge_index = torch.tensor(list(edges), dtype=torch.long, device=device).t().contiguous()
    return x, edge_index, agent_ids

@torch.inference_mode()
def predict_gnn(inp: MinimalInput) -> Tuple[Dict[str, str], List[str]]:
    _load_gnn_once()
    x, edge_index, agent_ids = _build_graph_for_infer(inp)

    # forward same as training: model(x, edge_index)
    logits = _GNN_MODEL(x, edge_index)
    if isinstance(logits, (list, tuple)):
        logits = logits[0]
    probs = torch.softmax(logits, dim=-1)
    pred = probs.argmax(dim=-1).tolist()

    labels: Dict[str, str] = {}
    for i, aid in enumerate(agent_ids):
        cls_id = int(pred[i]) if i < len(pred) else 0
        if 0 <= cls_id < len(_ID2LABEL):
            labels[aid] = _ID2LABEL[cls_id]
        else:
            labels[aid] = str(cls_id)
    return labels, agent_ids

# ===================== Route (only this contract) =====================
@app.post("/generate")
async def generate(request: Request):
    try:
        body = await request.json()
        req = UnifiedReq(**body)  # parse strictly per your client
        engine = req.engine.lower()
        if engine not in {"gnn","llm"}:
            return {"engine": engine, "ok": False, "labels": None,
                    "agent_ids": [], "error": "engine must be 'gnn' or 'llm'"}

        if engine == "gnn":
            try:
                labels, agent_ids = predict_gnn(req.input)
                risk_scores = risk_mapping(req.input.type, labels)
                return {"engine": "gnn", "ok": True, "labels": labels,
                        "agent_ids": agent_ids, "error": None,
                        "risk": risk_scores}
            except Exception as e:
                traceback.print_exc()
                return {"engine": "gnn", "ok": False, "labels": None,
                        "agent_ids": [], "error": f"gnn-exec: {e}"}

        # engine == "llm"
        try:
            prompt, agent_ids = build_prompt_from_minimal(req.input)
            gen = req.gen or GenParams()
            res = reply_llm(prompt, agent_ids, gen)
            if res.get("labels"):
                res["risk"] = risk_mapping(req.input.type, res["labels"])
            return res
        except Exception as e:
            traceback.print_exc()
            return {"engine": "llm", "ok": False, "labels": None,
                    "agent_ids": [], "error": f"llm-exec: {e}"}

    except Exception as e:
        traceback.print_exc()
        return {"engine": "llm", "ok": False, "labels": None,
                "agent_ids": [], "error": f"server: {e}"}

@app.get("/health")
def health():
    return {"status": "ok", "device": device, "torch": torch.__version__}

E5_MODEL_NAME = "intfloat/e5-base-v2"
E5_LOCAL_DIR = Path("/app/GNN/embedder/e5")

def ensure_e5_embedder():
    """
    Ensure the local E5 embedder exists.
    If not found, automatically download to /app/GNN/embedder/e5
    """
    E5_LOCAL_DIR.mkdir(parents=True, exist_ok=True)

    if any(E5_LOCAL_DIR.iterdir()):
        print(f"[E5] Found existing embedder at {E5_LOCAL_DIR}, skip download.")
        return

    print(f"[E5] No E5 embedder found at {E5_LOCAL_DIR}. Downloading {E5_MODEL_NAME} ...")

    try:
        model = SentenceTransformer(E5_MODEL_NAME)
        model.save(str(E5_LOCAL_DIR))
        print(f"[E5] Download completed and saved to {E5_LOCAL_DIR}.")
    except Exception as e:
        print("[E5] ERROR during download:", e)
        raise

@app.on_event("startup")
def startup_event():
    ensure_e5_embedder()
