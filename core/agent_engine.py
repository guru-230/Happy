"""
GenesisAI Studio v2.0 Pro — Upgraded Autonomous Desktop Agent & BM25 RAG Engine
Includes:
  - BM25-style TF-IDF Knowledge Retrieval (higher quality answers!)
  - Autonomous Desktop Tools:
      1. Safe Calculator (math & formulas)
      2. Task Planner (breaks goals into executable steps)
      3. Sandboxed Desktop File Creator / Reader (agent_workspace/)
      4. Hardware & System Profiler Tool
      5. Live Online Multi-Source Lookup (Wikipedia / arXiv)
      6. Persistent Agent Memory Notes
"""

from __future__ import annotations

import ast
import math
import operator
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from core.data_harvester import DatasetManager, MultiSourceHarvester
from core.hardware import detect_hardware
from core.tokenizer import BPETokenizer

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
}
_SAFE_FUNCS = {"sqrt": math.sqrt, "abs": abs, "round": round, "sin": math.sin, "cos": math.cos, "log": math.log, "pow": pow}


def safe_calculate(expr: str) -> str:
    try:
        tree = ast.parse(expr.strip(), mode="eval")

        def _ev(node):
            if isinstance(node, ast.Expression):
                return _ev(node.body)
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                return node.value
            if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
                return _SAFE_OPS[type(node.op)](_ev(node.left), _ev(node.right))
            if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
                return _SAFE_OPS[type(node.op)](_ev(node.operand))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
                return _SAFE_FUNCS[node.func.id](*[_ev(a) for a in node.args])
            raise ValueError("Unsupported math expression")

        res = _ev(tree)
        return str(round(res, 6) if isinstance(res, float) else res)
    except Exception as exc:
        return f"Calculator error: {exc}"


def _tokenize_words(text: str) -> List[str]:
    return [w.lower() for w in re.findall(r"[a-zA-Z0-9_]+", text) if len(w) > 2]


class GenesisProAgentEngine:
    def __init__(self, model, tokenizer: BPETokenizer, dataset: DatasetManager, workspace_dir: str = "agent_workspace") -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.dataset = dataset
        self.harvester = MultiSourceHarvester()
        self.workspace = Path(workspace_dir)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.notes: List[str] = []

    def _bm25_retrieve(self, query: str) -> Tuple[Optional[str], float]:
        """BM25-inspired weighted retrieval across instruction pairs & knowledge corpus."""
        q_terms = _tokenize_words(query)
        if not q_terms:
            return None, 0.0

        docs: List[Tuple[str, List[str], float]] = []
        for q, a in self.dataset.instruction_pairs:
            docs.append((a, _tokenize_words(q + " " + a), 1.25))
        for doc in self.dataset.raw_texts:
            if "<USER>" not in doc:
                docs.append((doc, _tokenize_words(doc), 1.0))

        if not docs:
            return None, 0.0

        N = len(docs)
        avg_dl = sum(len(d[1]) for d in docs) / max(N, 1)
        df = Counter()
        for _, words, _ in docs:
            for w in set(words):
                df[w] += 1

        best_text, best_score = None, 0.0
        k1, b = 1.5, 0.75
        for text, words, boost in docs:
            tf = Counter(words)
            dl = len(words)
            score = 0.0
            for t in q_terms:
                if t in tf:
                    idf = math.log(1.0 + (N - df[t] + 0.5) / (df[t] + 0.5))
                    freq = tf[t]
                    score += idf * ((freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * dl / max(avg_dl, 1.0))))
            score *= boost
            if score > best_score:
                best_score = score
                best_text = text

        return best_text, round(best_score, 3)

    def _run_tools(self, user_input: str) -> List[Dict[str, str]]:
        trace: List[Dict[str, str]] = []
        lower = user_input.lower()
        handled = False

        # 1. Hardware / System Check Tool
        if any(k in lower for k in ["system info", "hardware", "my gpu", "my pc", "check ram", "check cpu"]):
            hw = detect_hardware()
            obs = f"OS: {hw['os']} | CPU Cores: {hw['cpu_cores']} | RAM: {hw['ram_gb']} GB | Device: {hw['device']} | GPU: {hw['gpu_name']}"
            trace.append({"thought": "Inspecting desktop hardware & GPU availability.", "action": "system_info()", "observation": obs})
            handled = True

        # 2. Safe Desktop File Creation Tool (strictly inside agent_workspace/)
        file_match = re.search(r"create file\s+([a-zA-Z0-9_\-\.]+)\s+with\s+(.+)", user_input, flags=re.I)
        if file_match:
            fname = Path(file_match.group(1)).name
            content = file_match.group(2).strip()
            target = self.workspace / fname
            target.write_text(content, encoding="utf-8")
            trace.append({
                "thought": f"Creating requested file '{fname}' inside safe desktop workspace.",
                "action": f"write_workspace_file({fname})",
                "observation": f"Saved '{target}' ({len(content)} chars).",
            })
            handled = True

        # 3. Calculator Tool
        if not handled and re.search(r"(?:calculate|compute|solve|sqrt|\d+\s*[\+\-\*/\^]\s*\d+)", lower):
            expr = re.sub(r"[^0-9\+\-\*/\.\(\)\s,a-zA-Z]", "", user_input)
            expr = re.sub(r"\b(calculate|compute|solve|what|is|the|value|of|please)\b", "", expr, flags=re.I).strip()
            if expr:
                obs = safe_calculate(expr)
                trace.append({"thought": f"Solving math expression `{expr}` accurately.", "action": f"calculator({expr})", "observation": obs})
                handled = True

        # 4. Note / Memory Tool
        if lower.startswith("remember "):
            note = user_input[9:].strip()
            self.notes.append(note)
            trace.append({"thought": "Saving note to agent memory.", "action": "save_note()", "observation": f"Remembered: {note}"})
            handled = True

        # 5. Task Planner Tool
        if not handled and any(k in lower for k in ["plan", "roadmap", "steps", "automate", "strategy"]):
            obs = "1) Define goal & desktop triggers  2) Harvest domain data  3) Train RMSNorm+SwiGLU model  4) Benchmark & verify  5) Run with safety approvals"
            trace.append({"thought": "Generating an actionable step-by-step plan.", "action": "task_planner()", "observation": obs})
            handled = True

        # 6. Online Search Tool
        if not handled and any(k in lower for k in ["search online", "wikipedia", "arxiv", "look up online"]):
            topic = re.sub(r"(?i)(search online|wikipedia|arxiv|look up online|about|for)", "", user_input).strip()
            if topic:
                txts, _, msg = self.harvester.fetch_wikipedia(topic, max_articles=1)
                obs = txts[0][:320] + "..." if txts else msg
                trace.append({"thought": f"Searching live online knowledge for '{topic}'.", "action": f"online_search({topic})", "observation": obs})
                handled = True

        # 7. BM25 Trained Knowledge Base
        if not handled:
            hit, score = self._bm25_retrieve(user_input)
            if hit and score >= 0.8:
                trace.append({"thought": f"Found high-relevance match in trained knowledge base (BM25={score}).", "action": "bm25_rag_lookup()", "observation": hit[:360]})

        return trace

    def respond(
        self,
        user_input: str,
        decoding_mode: str = "hybrid",
        temperature: float = 0.75,
        top_k: int = 24,
        top_p: float = 0.92,
        repetition_penalty: float = 1.15,
        max_new_tokens: int = 40,
    ) -> Dict[str, object]:
        ai_mode = self.model.config.ai_mode
        prompt_ids = self.tokenizer.encode(f"<BOS> <USER> {user_input} <AI>")
        gen_ids, stats = self.model.generate(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            eos_id=self.tokenizer.eos_id,
        )
        raw_neural = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        avg_conf = round(sum(s["prob"] for s in stats) / max(len(stats), 1), 3)

        trace = self._run_tools(user_input) if ai_mode == "autonomous" else []

        if decoding_mode == "neural":
            final_text = raw_neural or "(Model warming up — train more steps)"
        elif trace:
            final_text = " | ".join(s["observation"] for s in trace)
        else:
            hit, score = self._bm25_retrieve(user_input)
            if hit and score >= 1.2:
                final_text = hit
            else:
                # Smart Auto-Learn Online Fallback: if unknown fact, look up Wikipedia & remember it!
                learned = None
                try:
                    q_clean = re.sub(r"(?i)^(what is|who is|where is|tell me about|explain|define)\s+", "", user_input).strip(" ?.")
                    if len(q_clean) >= 2:
                        txts, _, _ = self.harvester.fetch_wikipedia(q_clean, max_articles=1, timeout=6)
                        if txts:
                            snippet = ". ".join(txts[0].split(". ")[:2]).strip()
                            if snippet:
                                learned = snippet + ("" if snippet.endswith(".") else ".")
                                self.dataset.add_source("custom_qa", user_input, learned)
                                trace.append({"thought": f"Fact not in local memory yet — fetched & learned from Wikipedia.", "action": f"auto_learn_online({q_clean})", "observation": learned[:260]})
                except Exception:
                    learned = None
                final_text = learned or (hit if (hit and score >= 0.8) else (raw_neural or "Add more data or run Cloud Training to teach me this!"))

        return {
            "ai_mode": ai_mode,
            "decoding_mode": decoding_mode,
            "response": final_text,
            "raw_neural_output": raw_neural,
            "avg_token_confidence": avg_conf,
            "tokens_generated": len(gen_ids),
            "agent_trace": trace,
        }
