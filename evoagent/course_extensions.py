"""Review arms added for the CSYE 7380 final project (not in the original EvoAgent).

* ``RagSingleReviewer`` - embeddings + retrieval-augmented generation (weeks 5 and 8):
  the project's own review checklists (``skills/*/SKILL.md``) are split into
  sections, embedded once, and the sections most similar to the diff are put
  into the single reviewer's prompt.
* ``SelfConsistencyReviewer`` - sampling temperature and voting (week 4): the
  single reviewer is asked K times at temperature T > 0 and a finding is kept
  only if a majority of the samples report it.

Both reuse ``SingleModelReviewer`` (one LLM call, same prompt and parser), so
any difference against the ``single-llm`` arm comes from retrieval or voting.
"""
import glob
import hashlib
import json
import math
import os
import time
import urllib.error
import urllib.request
from collections import Counter
from typing import Dict, List, Sequence, Tuple

from .evaluation_v2 import SINGLE_REVIEW_PROMPT, SingleModelReviewer
from .finding_identity import canonical_identity
from .llm import JsonChatClient
from .models import Finding
from .telemetry import ExecutionLedger

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEMINI_OPENAI_URL = "https://generativelanguage.googleapis.com/v1beta/openai"


# --------------------------------------------------------------------------- embeddings
class EmbeddingClient:
    """OpenAI-compatible /embeddings client with an on-disk cache.

    Texts are cached by SHA-256 so re-running an experiment does not pay for
    (or wait on) the same embeddings twice.
    """

    def __init__(self, api_key: str, model: str = "gemini-embedding-001",
                 base_url: str = GEMINI_OPENAI_URL,
                 cache_path: str = os.path.join(ROOT, "output", "embedding_cache.json")):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.cache_path = cache_path
        self._cache: Dict[str, List[float]] = {}
        if os.path.exists(cache_path):
            with open(cache_path, encoding="utf-8") as handle:
                self._cache = json.load(handle)

    def _key(self, text: str) -> str:
        return hashlib.sha256((self.model + "\0" + text).encode("utf-8")).hexdigest()

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        missing = [t for t in dict.fromkeys(texts) if self._key(t) not in self._cache]
        for start in range(0, len(missing), 50):           # API batch size
            batch = missing[start:start + 50]
            for text, vector in zip(batch, self._request(batch)):
                self._cache[self._key(text)] = vector
        if missing:
            os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
            tmp = self.cache_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as handle:
                json.dump(self._cache, handle)
            os.replace(tmp, self.cache_path)
        return [self._cache[self._key(t)] for t in texts]

    def _request(self, batch: List[str]) -> List[List[float]]:
        data = json.dumps({"model": self.model, "input": batch}).encode("utf-8")
        headers = {"Authorization": "Bearer " + self.api_key, "Content-Type": "application/json"}
        for attempt in range(7):
            request = urllib.request.Request(self.base_url + "/embeddings", data=data,
                                             headers=headers, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    body = json.loads(response.read().decode("utf-8"))
                items = body["data"]   # Gemini omits "index"; order follows the input
                items = sorted(items, key=lambda d: d["index"]) if all("index" in d for d in items) else items
                return [item["embedding"] for item in items]
            except urllib.error.HTTPError as exc:
                if exc.code not in (429, 500, 502, 503, 504) or attempt == 6:
                    raise
            except urllib.error.URLError:
                if attempt == 6:
                    raise
            time.sleep(min(60.0, 2.0 ** (attempt + 1)))
        raise RuntimeError("embedding request failed")


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def added_code(diff: str) -> str:
    """Only the lines a PR adds: that is what the reviewer is asked to judge."""
    return "\n".join(line[1:] for line in diff.splitlines()
                     if line.startswith("+") and not line.startswith("+++"))


# --------------------------------------------------------------------------- knowledge base
def load_guideline_chunks(skills_dir: str = os.path.join(ROOT, "skills")) -> List[Dict[str, str]]:
    """Split every SKILL.md into its '## ' sections; each section is one retrievable chunk."""
    chunks = []
    for path in sorted(glob.glob(os.path.join(skills_dir, "*", "SKILL.md"))):
        skill = os.path.basename(os.path.dirname(path))
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        body = text.split("---", 2)[-1]               # drop YAML front matter
        section, lines = "intro", []
        for line in body.splitlines() + ["## <end>"]:
            if line.startswith("## "):
                content = "\n".join(lines).strip()
                if len(content) > 40:
                    chunks.append({"id": "%s/%s" % (skill, section), "text": content})
                section, lines = line[3:].strip().lower().replace(" ", "-"), []
            else:
                lines.append(line)
    return chunks


class GuidelineRetriever:
    """Embed the checklist chunks once; return the k most similar to a query."""

    def __init__(self, embedder: EmbeddingClient, chunks: List[Dict[str, str]]):
        self.embedder = embedder
        self.chunks = chunks
        self.vectors = embedder.embed([c["id"] + "\n" + c["text"] for c in chunks])

    def top_k(self, query: str, k: int = 4) -> List[Tuple[float, Dict[str, str]]]:
        q = self.embedder.embed([query])[0]
        scored = sorted(((cosine(q, v), c) for v, c in zip(self.vectors, self.chunks)),
                        key=lambda item: -item[0])
        return scored[:k]


# --------------------------------------------------------------------------- review arms
RAG_PROMPT = SINGLE_REVIEW_PROMPT + """
The field "relevant_review_guidelines" holds excerpts of the team's review checklists
retrieved for this diff. Use them as reference; report only defects that are really present."""


class RagSingleReviewer(SingleModelReviewer):
    """single-llm + retrieved checklist sections in the prompt (one LLM call)."""

    def __init__(self, client: JsonChatClient, retriever: GuidelineRetriever,
                 total_token_budget: int = 12000, total_time_budget_seconds: int = 240, k: int = 4):
        super().__init__("single-llm", client, total_token_budget, total_time_budget_seconds)
        self.arm = self.name = "single-llm-rag"
        self.retriever = retriever
        self.k = k
        self.last_retrieved: List[str] = []

    def review_case(self, case: dict, parsed) -> List[Finding]:
        ledger = ExecutionLedger(self.arm)
        hits = self.retriever.top_k(added_code(case["diff"]) or case["diff"], self.k)
        self.last_retrieved = [c["id"] for _, c in hits]
        payload = {
            "repository": str(case.get("repository", "")),
            "pull_request": case.get("pull_request"),
            "unified_diff": case["diff"],
            "changed_files": list(parsed.files),
            "relevant_review_guidelines": [
                {"source": c["id"], "similarity": round(score, 3), "text": c["text"][:1500]}
                for score, c in hits
            ],
        }
        result = self.client.complete_json("single-reviewer", RAG_PROMPT,
                                           json.dumps(payload, ensure_ascii=False), ledger,
                                           max_tokens=self.total_token_budget)
        findings = self._parse_findings(result.get("findings"), parsed)
        self._last_execution = ledger.summary()
        self._last_execution["retrieved"] = self.last_retrieved
        return self._merge(findings)


class SelfConsistencyReviewer(SingleModelReviewer):
    """Ask the single reviewer K times at temperature T; keep majority findings."""

    def __init__(self, client: JsonChatClient, samples: int = 5, temperature: float = 0.7,
                 total_token_budget: int = 12000, total_time_budget_seconds: int = 600):
        sampling = JsonChatClient(client.base_url, client.api_key, client.model,
                                  provider=client.provider, timeout=client.timeout,
                                  temperature=temperature)
        super().__init__("single-llm", sampling, total_token_budget, total_time_budget_seconds)
        self.arm = self.name = "single-llm-vote%d" % samples
        self.samples = samples
        self.last_votes: List[int] = []

    @staticmethod
    def _key(finding: Finding) -> Tuple[str, int, str]:
        # Bucket nearby lines together so "line 12" and "line 13" count as one vote.
        return (finding.path, int(finding.line) // 3,
                canonical_identity(finding.rule_id, finding.cwe))

    def review_case(self, case: dict, parsed) -> List[Finding]:
        totals = Counter()
        best: Dict[Tuple[str, int, str], Finding] = {}
        usage = Counter()
        for _ in range(self.samples):
            seen = set()
            for finding in super().review_case(case, parsed):
                key = self._key(finding)
                if key in seen:
                    continue
                seen.add(key)
                totals[key] += 1
                if key not in best or finding.confidence > best[key].confidence:
                    best[key] = finding
            for field in ("llm_calls", "input_tokens", "output_tokens", "total_tokens"):
                usage[field] += int(self._last_execution.get(field) or 0)
        need = self.samples // 2 + 1
        kept = [best[k] for k, votes in totals.items() if votes >= need]
        self.last_votes = sorted(totals.values(), reverse=True)
        self._last_execution = dict(usage, votes=self.last_votes)
        return self._merge(kept)


ANCHORED_PROMPT = SINGLE_REVIEW_PROMPT + """
The field "added_lines" lists every added line with its exact path and new-file line number.
Copy "path" and "line" from that list; do not compute line numbers from the hunk headers."""


class LineAnchoredReviewer(SingleModelReviewer):
    """single-llm + an explicit (path, line, code) table of the added lines.

    Diagnostic finding: given only a unified diff, the model must count lines
    from the "@@ +start" hunk headers and usually gets them wrong, so its
    findings land on unchanged lines and are discarded. This arm hands it the
    numbers instead (still one LLM call)."""

    def __init__(self, client: JsonChatClient, total_token_budget: int = 12000,
                 total_time_budget_seconds: int = 240):
        super().__init__("single-llm", client, total_token_budget, total_time_budget_seconds)
        self.arm = self.name = "single-llm-anchored"

    def review_case(self, case: dict, parsed) -> List[Finding]:
        ledger = ExecutionLedger(self.arm)
        payload = {
            "repository": str(case.get("repository", "")),
            "pull_request": case.get("pull_request"),
            "unified_diff": case["diff"],
            "changed_files": list(parsed.files),
            "added_lines": [{"path": item.path, "line": int(item.line), "code": item.content}
                            for item in parsed.added_lines],
        }
        result = self.client.complete_json("single-reviewer", ANCHORED_PROMPT,
                                           json.dumps(payload, ensure_ascii=False), ledger,
                                           max_tokens=self.total_token_budget)
        findings = self._parse_findings(result.get("findings"), parsed)
        self._last_execution = ledger.summary()
        return self._merge(findings)
