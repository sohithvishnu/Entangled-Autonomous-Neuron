import os, time, math, json, hashlib, requests
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple

np.random.seed(42)

# ------------------- Utility embeddings -------------------
def deterministic_embedding(text: str, dim=64, seed_offset=0):
    h = hashlib.blake2b(text.encode('utf-8'), digest_size=8).digest()
    seed = int.from_bytes(h, 'big') ^ seed_offset
    rng = np.random.RandomState(seed % (2**32))
    vec = rng.normal(size=(dim,)).astype(np.float32)
    norm = np.linalg.norm(vec) + 1e-9
    return (vec / norm).astype(np.float32)

def cosine_sim(a,b):
    a = np.asarray(a); b = np.asarray(b)
    if a.ndim==1 and b.ndim==2:
        an = np.linalg.norm(a)+1e-9
        bn = np.linalg.norm(b, axis=1)+1e-9
        return (b @ a) / (bn * an)
    elif a.ndim==1 and b.ndim==1:
        return float(a.dot(b) / ((np.linalg.norm(a)+1e-9)*(np.linalg.norm(b)+1e-9)))
    else:
        raise ValueError("Unsupported dims")

# ------------------- Memory & Graph -------------------
@dataclass
class MemorySlot:
    key: np.ndarray
    val: Any
    score: float
    ts: float
    tag: Optional[str] = None

@dataclass
class EpisodicMemory:
    slots: List[MemorySlot] = field(default_factory=list)
    max_slots: int = 256
    dim: int = 64
    def query(self, q: np.ndarray, topk=4):
        if len(self.slots)==0:
            return [], [], []
        keys = np.stack([s.key for s in self.slots], axis=0)
        sims = cosine_sim(q, keys)
        idx = np.argsort(-sims)[:min(topk, len(sims))]
        return [self.slots[i] for i in idx], sims[idx].tolist(), idx.tolist()
    def write(self, key: np.ndarray, val: Any, score: float=1.0, tag: Optional[str]=None):
        ts = time.time()
        if len(self.slots) < self.max_slots:
            self.slots.append(MemorySlot(key=key, val=val, score=score, ts=ts, tag=tag))
        else:
            scores = np.array([s.score for s in self.slots])
            victim = int(np.argmin(scores))
            self.slots[victim] = MemorySlot(key=key, val=val, score=score, ts=ts, tag=tag)

@dataclass
class GraphNode:
    id: str
    type: str
    attrs: Dict[str, Any]
    created: float = field(default_factory=time.time)
    
@dataclass
class GraphEdge:
    src: str
    dst: str
    rel: str
    attrs: Dict[str, Any]
    created: float = field(default_factory=time.time)

class RelationalGraph:
    def __init__(self):
        self.nodes: Dict[str, GraphNode] = {}
        self.edges: List[GraphEdge] = []
    def add_node(self, nid, ntype, attrs=None):
        if nid in self.nodes:
            self.nodes[nid].attrs.update(attrs or {})
        else:
            self.nodes[nid] = GraphNode(id=nid, type=ntype, attrs=attrs or {})
    def add_edge(self, src, dst, rel, attrs=None):
        self.edges.append(GraphEdge(src=src, dst=dst, rel=rel, attrs=attrs or {}))
    def find_nodes_by_attr(self, key, value):
        out = [n for n in self.nodes.values() if n.attrs.get(key)==value]
        return out
    def to_networkx(self):
        try:
            import networkx as nx
        except Exception:
            return None
        G = nx.DiGraph()
        for nid,node in self.nodes.items():
            G.add_node(nid, **node.attrs)
        for e in self.edges:
            G.add_edge(e.src, e.dst, rel=e.rel, **e.attrs)
        return G
    def __repr__(self):
        nodes = {k: v.attrs for k,v in self.nodes.items()}
        edges = [dict(src=e.src,dst=e.dst,rel=e.rel,attrs=e.attrs) for e in self.edges]
        return json.dumps({"nodes":nodes,"edges":edges}, indent=2, default=str)

# ------------------- EAN Neuron -------------------
class EAN_Neuron:
    def __init__(self, id='neuron-1', embed_dim=64, mem_slots=256, use_ollama=False, ollama_host='http://localhost:11434'):
        self.id = id
        self.embed_dim = embed_dim
        rng = np.random.RandomState(abs(hash(id)) % (2**32))
        self.W = rng.normal(scale=0.1, size=(embed_dim,))
        self.b = 0.0
        self.mem = EpisodicMemory(max_slots=mem_slots, dim=embed_dim)
        self.graph = RelationalGraph()
        self.traces: List[Dict[str,Any]] = []
        self.step_count = 0
        self.use_ollama = use_ollama or (os.environ.get('USE_OLLAMA','')=='1')
        self.ollama_host = os.environ.get('OLLAMA_HOST', ollama_host).rstrip('/')
    
    # Optional LLM-based extractor using Ollama (local)
    def llm_extract(self, text: str) -> List[Dict[str,Any]]:
        # This calls Ollama local HTTP API if available; otherwise fallback to heuristic.
        if not self.use_ollama:
            return self.parse_text_to_facts(text)
        try:
            prompt_text = "Extract persona facts from this text as JSON list of objects with keys: raw, subject, verb, tokens."
            prompt = prompt_text + "\nText: " + text
            payload = {
                "model": "llama3-2",
                "messages": [{"role":"user","content":prompt}],
                "max_tokens": 300
            }
            resp = requests.post(f"{self.ollama_host}/api/chat", json=payload, timeout=10.0)
            if resp.status_code==200:
                j = resp.json()
                content = None
                if 'choices' in j and len(j['choices'])>0 and 'message' in j['choices'][0]:
                    content = j['choices'][0]['message'].get('content')
                elif 'output' in j:
                    content = j['output']
                if content:
                    import re
                    m = re.search(r"(\[.*\])", content, re.S)
                    js = m.group(1) if m else content
                    try:
                        parsed = json.loads(js)
                        out = []
                        for it in parsed:
                            if 'raw' in it:
                                subj = it.get('subject') or (it.get('tokens',[None])[0] if it.get('tokens') else None)
                                verb = it.get('verb') or 'states'
                                out.append({'raw': it['raw'], 'subject': subj, 'verb': verb, 'tokens': it.get('tokens',[]), 'timestamp': time.time()})
                        return out
                    except Exception:
                        return self.parse_text_to_facts(text)
            return self.parse_text_to_facts(text)
        except Exception as e:
            return self.parse_text_to_facts(text)
    
    def parse_text_to_facts(self, text: str) -> List[Dict[str,Any]]:
        clauses = [c.strip() for c in text.replace('?', '.').split('.') if c.strip()]
        facts = []
        for c in clauses:
            tokens = [t.strip(' ,') for t in c.split() if len(t.strip(' ,'))>3]
            if len(tokens)==0: continue
            subj = tokens[0].lower()
            verb = 'states'
            if 'likes' in c.lower(): verb='likes'
            if 'love' in c.lower(): verb='likes'
            if 'hate' in c.lower(): verb='dislikes'
            if 'is' in c.lower(): verb='is'
            fact = {'raw': c, 'subject': subj, 'verb': verb, 'tokens': tokens, 'timestamp': time.time()}
            facts.append(fact)
        return facts
    
    def stat_score(self, embedding: np.ndarray) -> float:
        val = float(np.dot(self.W, embedding) + self.b)
        conf = math.tanh(val)
        return conf
    
    def integrate_fact(self, fact: Dict[str,Any]) -> Tuple[str, Optional[str]]:
        subj = fact['subject']
        verb = fact['verb']
        raw = fact['raw']
        nid = f"entity:{subj}"
        existing = self.graph.nodes.get(nid)
        explanation = None
        if not existing:
            self.graph.add_node(nid, ntype='entity', attrs={'label': subj, 'count':1})
            self.graph.add_node(f"utter:{int(fact['timestamp'])}", ntype='utterance', attrs={'text':raw})
            self.graph.add_edge(nid, f"utter:{int(fact['timestamp'])}", 'mentioned_in', {'text':raw})
            explanation = f"Created entity node {nid} and linked utterance."
        else:
            existing.attrs['count'] = existing.attrs.get('count',0)+1
            self.graph.add_node(f"utter:{int(fact['timestamp'])}", ntype='utterance', attrs={'text':raw})
            self.graph.add_edge(nid, f"utter:{int(fact['timestamp'])}", 'mentioned_in', {'text':raw})
            explanation = f"Updated existing entity {nid} with new mention."
        key = deterministic_embedding(f"{subj}:{verb}:{raw}", dim=self.embed_dim)
        self.mem.write(key, {'fact':fact, 'explanation':explanation}, score=1.0, tag='fact')
        return nid, explanation
    
    def step(self, text: str, verbose=False) -> Dict[str,Any]:
        self.step_count += 1
        trace = {'step': self.step_count, 'input': text, 'time': time.time(), 'actions': []}
        facts = self.llm_extract(text) if self.use_ollama else self.parse_text_to_facts(text)
        if verbose:
            print(f"[Neuron {self.id}] Parsed {len(facts)} fact(s).")
        for fact in facts:
            emb = deterministic_embedding(fact['raw'], dim=self.embed_dim)
            score = self.stat_score(emb)
            action = {'fact': fact, 'stat_score': score}
            trace['actions'].append(action)
            if abs(score) < 0.3:
                hits, sims, idx = self.mem.query(emb, topk=3)
                trace['actions'][-1]['memory_query'] = [{'sim':float(s),'val':h.val if isinstance(h.val, dict) else str(h.val)} for h,s in zip(hits,sims)]
                if len(hits)>0 and sims[0] > 0.6:
                    action['stat_boosted'] = True
                else:
                    action['stat_boosted'] = False
            nid, expl = self.integrate_fact(fact)
            trace['actions'][-1]['graph_integration'] = expl
        summary = self.summarize_recent(k=3)
        trace['summary'] = summary
        self.traces.append(trace)
        if verbose:
            print("Trace actions:", json.dumps(trace, indent=2, default=str))
        return trace
    
    def summarize_recent(self, k=5):
        recent = [ {'tag':s.tag, 'ts':s.ts, 'val':s.val} for s in self.mem.slots[-k:]]
        return {'mem_recent': recent, 'num_nodes': len(self.graph.nodes), 'num_edges': len(self.graph.edges)}
    
    def explain(self, last_n=5):
        return self.traces[-last_n:]
    
    def debug_view(self):
        return {'graph': repr(self.graph), 'mem_slots': len(self.mem.slots)}