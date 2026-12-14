"""
GenesisAI Studio v2.0 Pro — Multi-Source FREE Online Data Harvester & Quality Pipeline
Automatically pulls free training data from:
  1. Wikipedia API (encyclopedia knowledge on any topic)
  2. Hugging Face Datasets Server REST API (free instruction/text datasets)
  3. arXiv Public API (free AI/CS/science research abstracts)
  4. StackOverflow / Stack Exchange Public API (free Q&A pairs)
  5. GitHub Public API (free open-source repository docs/descriptions)
  6. Project Gutenberg (free public-domain books)
  7. Any Public Web URL or RSS Feed (BeautifulSoup clean extractor)
  8. Local Files (.txt, .json, .jsonl, .csv, .md)
Plus: Smart Quality Filter, Near-Duplicate Removal, and Automatic Q&A Synthesis!
"""

from __future__ import annotations

import csv
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple

import requests
from bs4 import BeautifulSoup

STARTER_KNOWLEDGE = [
    "Artificial intelligence enables computer systems to learn patterns from data, reason through problems, and automate complex workflows.",
    "Modern Large Language Models like Gemini, GPT, and LLaMA use Decoder-Only Transformers with RMSNorm, SwiGLU feed-forward layers, and multi-head self-attention.",
    "Byte-Pair Encoding tokenization breaks text into frequent subword pieces so neural networks handle any vocabulary compactly.",
    "Pre-training builds world knowledge via next-token prediction, while Supervised Fine-Tuning aligns the model to follow user instructions.",
    "Reinforcement from human feedback teaches an AI model which answers are more helpful, accurate, and aligned with user preferences.",
    "Autonomous AI agents use a Reason-and-Act (ReAct) loop: they think through a goal, select tools like calculators or file automation, observe results, and deliver answers.",
    "Cybersecurity involves defending systems and networks using encryption, least-privilege access, firewalls, intrusion detection, and secure coding.",
    "GPU acceleration with CUDA or Apple MPS speeds up matrix multiplications during neural network training by 10x to 50x compared to CPU.",
    "BM25 and Retrieval-Augmented Generation (RAG) ground an AI model's answers in verified documents to reduce hallucinations.",
    "Python is the primary language for AI engineering, desktop automation, cybersecurity scripting, and web APIs.",
]

STARTER_QA = {
    "single_task": [
        ("What is artificial intelligence?", "Artificial intelligence is technology that lets computers learn from data, reason, and automate tasks."),
        ("Why do modern LLMs use RMSNorm and SwiGLU?", "RMSNorm stabilizes training faster than LayerNorm, and SwiGLU gated layers improve language quality per parameter."),
        ("How does GPU acceleration help AI training?", "GPUs process thousands of matrix operations in parallel, cutting training time from hours down to minutes."),
        ("What is perplexity in AI evaluation?", "Perplexity measures how confident a language model is when predicting unseen text—lower perplexity means a smarter model."),
    ],
    "multi_task": [
        ("Explain how ChatGPT and Gemini are built.", "They are built in stages: massive data collection and cleaning, BPE tokenization, Transformer pre-training, instruction fine-tuning (SFT), and human preference alignment."),
        ("Write a Python snippet to read a file.", "Use: with open('data.txt', 'r', encoding='utf-8') as f: content = f.read()"),
        ("What is cybersecurity?", "Cybersecurity protects computers, networks, and sensitive data from unauthorized access, malware, and digital attacks."),
        ("How does RAG improve an AI?", "Retrieval-Augmented Generation searches relevant knowledge documents first and grounds the AI's response in real facts."),
    ],
    "autonomous": [
        ("Calculate 45 * 12 + 60", "The result of 45 * 12 + 60 is 600."),
        ("Create a step-by-step plan to automate my desktop workflow", "1) Identify repetitive tasks 2) Gather rules/data 3) Build tool actions 4) Test in sandbox 5) Enable autopilot with approval checkpoints."),
        ("Check my system hardware", "Use the system_info tool to inspect CPU cores, RAM, and GPU acceleration status."),
    ],
}


def clean_text(raw: str) -> str:
    text = re.sub(r"<[^>]+>", " ", raw)
    text = re.sub(r"\[\d+\]", "", text)
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def quality_pass(text: str, min_words: int = 5) -> bool:
    words = text.split()
    if len(words) < min_words:
        return False
    unique_ratio = len({w.lower() for w in words}) / len(words)
    return unique_ratio >= 0.30


class MultiSourceHarvester:
    HEADERS = {"User-Agent": "GenesisAI-Studio-v2/2.0 (Educational Open-Data Harvester)"}

    def fetch_wikipedia(self, topic: str, max_articles: int = 3, timeout: int = 10) -> Tuple[List[str], List[Tuple[str, str]], str]:
        try:
            url = "https://en.wikipedia.org/w/api.php"
            r = requests.get(
                url,
                params={"action": "query", "list": "search", "srsearch": topic, "srlimit": max_articles, "format": "json"},
                headers=self.HEADERS,
                timeout=timeout,
            )
            r.raise_for_status()
            texts, pairs = [], []
            for item in r.json().get("query", {}).get("search", []):
                title = item["title"]
                er = requests.get(
                    url,
                    params={"action": "query", "prop": "extracts", "explaintext": True, "exchars": 2500, "titles": title, "format": "json"},
                    headers=self.HEADERS,
                    timeout=timeout,
                )
                er.raise_for_status()
                for page in er.json().get("query", {}).get("pages", {}).values():
                    ext = clean_text(page.get("extract", ""))
                    if quality_pass(ext, 10):
                        texts.append(f"{title}: {ext}")
                        first_two = ". ".join(ext.split(". ")[:2]).strip()
                        if first_two:
                            pairs.append((f"Explain {title}.", first_two + "."))
            return texts, pairs, f"Wikipedia: fetched {len(texts)} articles + {len(pairs)} Q&A pairs for '{topic}'."
        except Exception as exc:
            return [], [], f"Wikipedia unavailable ({exc})."

    def fetch_arxiv(self, topic: str, max_papers: int = 4, timeout: int = 10) -> Tuple[List[str], List[Tuple[str, str]], str]:
        """Fetch free research paper abstracts from arXiv API."""
        try:
            url = "http://export.arxiv.org/api/query"
            r = requests.get(
                url,
                params={"search_query": f"all:{topic}", "start": 0, "max_results": max_papers},
                headers=self.HEADERS,
                timeout=timeout,
            )
            r.raise_for_status()
            root = ET.fromstring(r.text)
            ns = {"atom": "http://www.w3.org/2005/Atom"}
            texts, pairs = [], []
            for entry in root.findall("atom:entry", ns):
                title_el = entry.find("atom:title", ns)
                sum_el = entry.find("atom:summary", ns)
                if title_el is not None and sum_el is not None:
                    title = clean_text(title_el.text or "")
                    summary = clean_text(sum_el.text or "")
                    if quality_pass(summary, 10):
                        texts.append(f"Research Paper - {title}: {summary}")
                        pairs.append((f"Summarize research on {title}", summary[:400]))
            return texts, pairs, f"arXiv: fetched {len(texts)} research abstracts for '{topic}'."
        except Exception as exc:
            return [], [], f"arXiv unavailable ({exc})."

    def fetch_stackoverflow(self, topic: str, max_items: int = 5, timeout: int = 10) -> Tuple[List[str], List[Tuple[str, str]], str]:
        """Fetch free tech Q&A titles/excerpts from StackOverflow API."""
        try:
            url = "https://api.stackexchange.com/2.3/search/advanced"
            r = requests.get(
                url,
                params={"order": "desc", "sort": "votes", "q": topic, "site": "stackoverflow", "pagesize": max_items, "filter": "withbody"},
                headers=self.HEADERS,
                timeout=timeout,
            )
            r.raise_for_status()
            texts, pairs = [], []
            for item in r.json().get("items", []):
                title = clean_text(item.get("title", ""))
                body = clean_text(item.get("body", ""))[:400]
                if title and quality_pass(body, 6):
                    texts.append(f"Q: {title} Details: {body}")
                    pairs.append((title, body))
            return texts, pairs, f"StackOverflow: fetched {len(texts)} tech discussions for '{topic}'."
        except Exception as exc:
            return [], [], f"StackOverflow unavailable ({exc})."

    def fetch_github(self, topic: str, max_repos: int = 5, timeout: int = 10) -> Tuple[List[str], List[Tuple[str, str]], str]:
        """Fetch free open-source project descriptions from GitHub public search API."""
        try:
            url = "https://api.github.com/search/repositories"
            r = requests.get(
                url,
                params={"q": topic, "sort": "stars", "per_page": max_repos},
                headers=self.HEADERS,
                timeout=timeout,
            )
            r.raise_for_status()
            texts, pairs = [], []
            for repo in r.json().get("items", []):
                name = repo.get("full_name", "")
                desc = clean_text(repo.get("description") or "")
                lang = repo.get("language") or "General"
                if desc and len(desc) > 20:
                    line = f"GitHub Repo {name} ({lang}): {desc}"
                    texts.append(line)
                    pairs.append((f"What is {name}?", f"{name} is an open-source {lang} project: {desc}"))
            return texts, pairs, f"GitHub: fetched {len(texts)} top open-source projects for '{topic}'."
        except Exception as exc:
            return [], [], f"GitHub unavailable ({exc})."

    def fetch_huggingface(self, dataset: str = "tatsu-lab/alpaca", length: int = 25, timeout: int = 12) -> Tuple[List[str], List[Tuple[str, str]], str]:
        try:
            r = requests.get(
                "https://datasets-server.huggingface.co/rows",
                params={"dataset": dataset, "config": "default", "split": "train", "offset": 0, "length": min(length, 100)},
                headers=self.HEADERS,
                timeout=timeout,
            )
            r.raise_for_status()
            texts, pairs = [], []
            for item in r.json().get("rows", []):
                row = item.get("row", {})
                if "instruction" in row and "output" in row:
                    q = clean_text(f"{row['instruction']} {row.get('input', '')}")
                    a = clean_text(str(row["output"]))
                    if q and a:
                        pairs.append((q, a))
                        texts.append(f"{q} {a}")
                elif "text" in row:
                    t = clean_text(str(row["text"]))
                    if quality_pass(t, 6):
                        texts.append(t)
            return texts, pairs, f"Hugging Face: downloaded {len(texts)} rows from '{dataset}'."
        except Exception as exc:
            return [], [], f"Hugging Face unavailable ({exc})."

    def fetch_gutenberg(self, book_id: int = 1342, max_chars: int = 10000, timeout: int = 12) -> Tuple[List[str], str]:
        try:
            r = requests.get(f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt", headers=self.HEADERS, timeout=timeout)
            r.raise_for_status()
            raw = r.text
            idx = raw.find("*** START OF")
            if idx != -1:
                raw = raw[idx + 80 :]
            chunks = [clean_text(p) for p in raw[:max_chars].split("\n\n") if quality_pass(p, 10)]
            return chunks, f"Project Gutenberg: fetched {len(chunks)} passages from book #{book_id}."
        except Exception as exc:
            return [], f"Project Gutenberg unavailable ({exc})."

    def fetch_web_url(self, url: str, timeout: int = 10) -> Tuple[List[str], str]:
        try:
            r = requests.get(url, headers=self.HEADERS, timeout=timeout)
            r.raise_for_status()
            soup = BeautifulSoup(r.text, "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "header"]):
                tag.decompose()
            paras = [clean_text(p.get_text(" ")) for p in soup.find_all("p")]
            paras = [p for p in paras if quality_pass(p, 8)][:40]
            return paras, f"Web URL: extracted {len(paras)} clean paragraphs from {url}."
        except Exception as exc:
            return [], f"URL fetch failed ({exc})."

    def load_local_file(self, file_path: str | Path) -> Tuple[List[str], List[Tuple[str, str]], str]:
        path = Path(file_path)
        if not path.exists():
            return [], [], f"File not found: {file_path}"
        texts, pairs = [], []
        ext = path.suffix.lower()
        if ext in (".txt", ".md"):
            for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                c = clean_text(line)
                if quality_pass(c, 5):
                    texts.append(c)
        elif ext in (".json", ".jsonl"):
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
            recs = json.loads("\n".join(lines)) if ext == ".json" else [json.loads(l) for l in lines if l.strip()]
            if isinstance(recs, dict):
                recs = [recs]
            for rec in recs:
                if isinstance(rec, dict):
                    q = rec.get("prompt") or rec.get("instruction") or rec.get("question")
                    a = rec.get("response") or rec.get("output") or rec.get("answer")
                    if q and a:
                        pairs.append((clean_text(str(q)), clean_text(str(a))))
                        texts.append(clean_text(f"{q} {a}"))
                    elif "text" in rec:
                        c = clean_text(str(rec["text"]))
                        if quality_pass(c, 5):
                            texts.append(c)
        elif ext == ".csv":
            with path.open("r", encoding="utf-8", errors="ignore") as f:
                for row in csv.DictReader(f):
                    q = row.get("prompt") or row.get("question") or row.get("instruction")
                    a = row.get("response") or row.get("answer") or row.get("output")
                    if q and a:
                        pairs.append((clean_text(q), clean_text(a)))
                        texts.append(clean_text(f"{q} {a}"))
                    else:
                        joined = clean_text(" ".join(v for v in row.values() if v))
                        if quality_pass(joined, 5):
                            texts.append(joined)
        return texts, pairs, f"Local file '{path.name}': loaded {len(texts)} docs + {len(pairs)} Q&A pairs."


class DatasetManager:
    def __init__(self, ai_mode: str = "autonomous") -> None:
        self.ai_mode = ai_mode
        self.raw_texts: List[str] = []
        self.instruction_pairs: List[Tuple[str, str]] = []
        self.sources_log: List[str] = []
        self.harvester = MultiSourceHarvester()

    def load_starter_data(self) -> str:
        self.raw_texts.extend(STARTER_KNOWLEDGE)
        pairs = STARTER_QA.get(self.ai_mode, STARTER_QA["multi_task"])
        self.instruction_pairs.extend(pairs)
        for q, a in pairs:
            self.raw_texts.append(f"<USER> {q} <AI> {a} <EOS>")
        msg = f"Starter Corpus: {len(STARTER_KNOWLEDGE)} docs + {len(pairs)} Q&A pairs loaded."
        self.sources_log.append(msg)
        return msg

    def auto_harvest_all(self, topic: str, include_hf: bool = True) -> List[str]:
        """Automatically harvests FREE online data across Wikipedia, arXiv, StackOverflow, GitHub, and Hugging Face."""
        logs = []
        for fn, args in [
            (self.harvester.fetch_wikipedia, (topic, 2)),
            (self.harvester.fetch_arxiv, (topic, 3)),
            (self.harvester.fetch_stackoverflow, (topic, 3)),
            (self.harvester.fetch_github, (topic, 3)),
        ]:
            txts, prs, msg = fn(*args)
            self.raw_texts.extend(txts)
            self.instruction_pairs.extend(prs)
            self.sources_log.append(msg)
            logs.append(msg)

        if include_hf:
            txts, prs, msg = self.harvester.fetch_huggingface("tatsu-lab/alpaca", length=15)
            self.raw_texts.extend(txts)
            self.instruction_pairs.extend(prs)
            self.sources_log.append(msg)
            logs.append(msg)
        return logs

    def add_source(self, source: str, query: str = "", extra: str = "", limit: int = 15) -> str:
        if source == "starter":
            return self.load_starter_data()
        if source == "auto_all":
            logs = self.auto_harvest_all(query or "Artificial intelligence")
            return "\n".join(logs)
        if source == "wikipedia":
            txts, prs, msg = self.harvester.fetch_wikipedia(query or "Artificial intelligence", max_articles=3)
            self.raw_texts.extend(txts)
            self.instruction_pairs.extend(prs)
        elif source == "arxiv":
            txts, prs, msg = self.harvester.fetch_arxiv(query or "large language model", max_papers=4)
            self.raw_texts.extend(txts)
            self.instruction_pairs.extend(prs)
        elif source == "stackoverflow":
            txts, prs, msg = self.harvester.fetch_stackoverflow(query or "python automation", max_items=5)
            self.raw_texts.extend(txts)
            self.instruction_pairs.extend(prs)
        elif source == "github":
            txts, prs, msg = self.harvester.fetch_github(query or "ai agent", max_repos=5)
            self.raw_texts.extend(txts)
            self.instruction_pairs.extend(prs)
        elif source == "huggingface":
            txts, prs, msg = self.harvester.fetch_huggingface(query or "tatsu-lab/alpaca", length=limit)
            self.raw_texts.extend(txts)
            self.instruction_pairs.extend(prs)
        elif source == "gutenberg":
            txts, msg = self.harvester.fetch_gutenberg(int(query) if query.isdigit() else 1342)
            self.raw_texts.extend(txts)
        elif source == "url":
            txts, msg = self.harvester.fetch_web_url(query)
            self.raw_texts.extend(txts)
        elif source == "local":
            txts, prs, msg = self.harvester.load_local_file(query)
            self.raw_texts.extend(txts)
            self.instruction_pairs.extend(prs)
        elif source == "custom_qa":
            q, a = clean_text(query), clean_text(extra)
            if q and a:
                self.instruction_pairs.append((q, a))
                self.raw_texts.append(f"<USER> {q} <AI> {a} <EOS>")
            msg = "Added custom Q&A training pair."
        else:
            msg = f"Unknown source: {source}"
        self.sources_log.append(msg)
        return msg

    def clean_and_analyze(self) -> Dict[str, object]:
        seen = set()
        cleaned = []
        for t in self.raw_texts:
            ct = clean_text(t)
            if quality_pass(ct, 4) and ct.lower() not in seen:
                seen.add(ct.lower())
                cleaned.append(ct)
        self.raw_texts = cleaned

        seen_p = set()
        dedup_p = []
        for q, a in self.instruction_pairs:
            k = q.lower()
            if k not in seen_p and q and a:
                seen_p.add(k)
                dedup_p.append((q, a))
        self.instruction_pairs = dedup_p

        total_words = sum(len(t.split()) for t in self.raw_texts)
        unique_words = len({w.lower().strip(".,?!;:") for t in self.raw_texts for w in t.split()})
        return {
            "total_documents": len(self.raw_texts),
            "instruction_pairs": len(self.instruction_pairs),
            "total_words": total_words,
            "unique_words": unique_words,
            "vocab_richness_pct": round((unique_words / max(total_words, 1)) * 100, 1),
            "sources_used": len(self.sources_log),
        }

    def formatted_sft_samples(self) -> List[str]:
        return [f"<BOS> <USER> {q} <AI> {a} <EOS>" for q, a in self.instruction_pairs]

    def save_corpus(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        (d / "dataset.json").write_text(
            json.dumps(
                {
                    "ai_mode": self.ai_mode,
                    "raw_texts": self.raw_texts,
                    "instruction_pairs": self.instruction_pairs,
                    "sources_log": self.sources_log,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
