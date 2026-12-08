"""Offline tests for the code added on top of EvoAgent for the course project.

Nothing here touches the network: HTTP calls are replaced with fake
``urlopen`` functions, LLM clients with scripted fakes, and the embedding
model with a tiny bag-of-words embedder.
"""
import contextlib
import importlib.util
import io
import json
import os
import re
import sys
import tempfile
import unittest
import urllib.error
from unittest import mock

from evoagent.agentic_core import BoundedRole
from evoagent.context_manager import ContextManager
from evoagent.course_extensions import (
    GuidelineRetriever,
    LineAnchoredReviewer,
    RagSingleReviewer,
    SelfConsistencyReviewer,
    cosine,
    load_guideline_chunks,
)
from evoagent.diff_parser import parse_unified_diff
from evoagent.evaluation_harness import validate_case
from evoagent.llm import JsonChatClient
from evoagent.runtime import ToolRegistry
from evoagent.telemetry import ExecutionLedger

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# A one-file diff whose added lines are 2 and 3 of app.py.
DIFF = (
    "--- a/app.py\n+++ b/app.py\n@@ -1,1 +1,3 @@\n"
    " import os\n"
    "+query = \"SELECT * FROM users WHERE id = \" + user_id\n"
    "+password = \"hunter2-production\"\n"
)


def _finding(line, rule_id, cwe, severity="high"):
    """Build one raw model finding in the JSON shape the reviewers parse."""
    return {
        "rule_id": rule_id, "cwe": cwe, "severity": severity,
        "title": "Finding on line %d" % line,
        "explanation": "A long enough explanation of the defect.",
        "path": "app.py", "line": line, "evidence": "code",
        "fix": "Apply the safe alternative.", "test": "Add a regression test.",
        "confidence": 0.8,
    }


# --------------------------------------------------------------------------- llm.py
class _FakeResponse:
    """Minimal stand-in for the object urllib.request.urlopen returns."""

    def __init__(self, body: dict):
        self._data = json.dumps(body).encode("utf-8")

    def read(self):
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def _chat_body(content: str) -> dict:
    """Wrap model text in an OpenAI-style chat-completions response."""
    return {
        "choices": [{"message": {"content": content}}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 3},
    }


class JsonChatClientTests(unittest.TestCase):
    def setUp(self):
        self.client = JsonChatClient(
            "https://llm.invalid/v1", "test-key", "test-model",
            max_retries=3, temperature=0.7,
        )
        self.requests = []

    def _urlopen(self, responses):
        """Return a fake urlopen that records each Request and replays `responses`.

        An item that is an exception is raised; anything else is returned.
        """
        queue = list(responses)

        def fake(request, timeout=None):
            self.requests.append(request)
            item = queue.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        return fake

    @staticmethod
    def _http_error(code):
        return urllib.error.HTTPError(
            "https://llm.invalid/v1/chat/completions", code, "error", {}, io.BytesIO(b"busy"),
        )

    def test_retries_503_with_a_fresh_request_each_attempt(self):
        fake = self._urlopen([
            self._http_error(503),
            _FakeResponse(_chat_body(json.dumps({"findings": []}))),
        ])
        ledger = ExecutionLedger("test")
        with mock.patch("urllib.request.urlopen", fake), \
                mock.patch("evoagent.llm.time.sleep") as sleep:
            result = self.client.complete_json("reviewer", "system", "user", ledger)
        self.assertEqual({"findings": []}, result)
        self.assertEqual(2, len(self.requests))
        # Re-sending one Request object makes some providers answer HTTP 400,
        # so every attempt must use a newly built Request with the same body.
        self.assertIsNot(self.requests[0], self.requests[1])
        self.assertEqual(self.requests[0].data, self.requests[1].data)
        self.assertEqual("POST", self.requests[1].get_method())
        sleep.assert_called_once()
        self.assertTrue(ledger.model_calls[-1].ok)

    def test_non_retryable_status_fails_without_retrying(self):
        fake = self._urlopen([self._http_error(400)])
        with mock.patch("urllib.request.urlopen", fake), \
                mock.patch("evoagent.llm.time.sleep") as sleep:
            with self.assertRaises(RuntimeError) as raised:
                self.client.complete_json("reviewer", "system", "user")
        self.assertIn("HTTP 400", str(raised.exception))
        self.assertEqual(1, len(self.requests))
        sleep.assert_not_called()

    def test_bare_json_array_is_wrapped_as_findings(self):
        items = [{"path": "app.py", "line": 2}]
        fake = self._urlopen([_FakeResponse(_chat_body(json.dumps(items)))])
        with mock.patch("urllib.request.urlopen", fake):
            result = self.client.complete_json("reviewer", "system", "user")
        self.assertEqual({"findings": items}, result)

    def test_temperature_and_max_tokens_are_sent_in_payload(self):
        fake = self._urlopen([_FakeResponse(_chat_body("{}"))])
        with mock.patch("urllib.request.urlopen", fake):
            self.client.complete_json("reviewer", "system", "user", max_tokens=321)
        payload = json.loads(self.requests[0].data.decode("utf-8"))
        self.assertEqual(0.7, payload["temperature"])
        self.assertEqual(321, payload["max_tokens"])
        self.assertEqual("test-model", payload["model"])


# --------------------------------------------------------------------------- agentic_core.py
class _ScriptedActionClient:
    """Fake LLM client that returns a fixed sequence of role actions."""

    provider = "fake"
    model = "fake-model"

    def __init__(self, actions):
        self.actions = list(actions)
        self.calls = 0

    def complete_json(self, role, _system, _user, ledger=None, max_tokens=None):
        self.calls += 1
        return dict(self.actions.pop(0))


class BoundedRoleTests(unittest.TestCase):
    def _run(self, actions):
        client = _ScriptedActionClient(actions)
        role = BoundedRole(
            "security", "Review the diff.", client,
            token_budget=10000, time_budget=60, max_steps=4,
            context_manager=ContextManager(),
        )
        result = role.run(json.dumps({"task": "review"}), ToolRegistry(), ExecutionLedger("test"))
        return result, client

    def test_one_malformed_action_is_fed_back_and_role_can_finish(self):
        result, client = self._run([
            {"action": "think", "reason": "not a valid action"},
            {"action": "final", "findings": []},
        ])
        self.assertEqual(2, client.calls)
        self.assertEqual(2, result["_steps"])
        feedback = result["_observations"][0]
        self.assertFalse(feedback["ok"])
        self.assertIn("Invalid action", feedback["error"])

    def test_two_malformed_actions_raise_value_error(self):
        with self.assertRaises(ValueError):
            self._run([
                {"action": "think"},
                {"action": ""},
                {"action": "final"},
            ])

    def test_delegate_alias_is_accepted_as_final(self):
        result, client = self._run([{"action": "delegate", "delegations": []}])
        self.assertEqual(1, client.calls)
        self.assertEqual(1, result["_steps"])
        self.assertEqual([], result["_observations"])


# --------------------------------------------------------------------------- course_extensions.py
class _KeywordEmbedder:
    """Deterministic bag-of-words embedder: one dimension per vocabulary word."""

    VOCABULARY = ("sql", "query", "password", "secret", "eval", "timeout")

    def __init__(self):
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        vectors = []
        for text in texts:
            words = re.findall(r"[a-z]+", text.lower())
            vectors.append([float(words.count(term)) for term in self.VOCABULARY])
        return vectors


class _RecordingClient:
    """Fake JSON client that returns one scripted reply per call and keeps payloads."""

    provider = "fake"
    model = "fake-model"

    def __init__(self, replies):
        self.replies = list(replies)
        self.payloads = []
        self.systems = []

    def complete_json(self, role, system, user, ledger=None, max_tokens=None):
        self.systems.append(system)
        self.payloads.append(json.loads(user))
        if ledger:
            ledger.record_model(role, self.provider, self.model,
                                {"prompt_tokens": 10, "completion_tokens": 5}, 1)
        return self.replies.pop(0)


class CourseExtensionTests(unittest.TestCase):
    CHUNKS = [
        {"id": "database-review/sql", "text": "Never build an SQL query by string concatenation."},
        {"id": "security-review/secrets", "text": "A password or secret must not be hardcoded."},
        {"id": "reliability-review/timeouts", "text": "Every network call needs a timeout."},
    ]

    def test_load_guideline_chunks_reads_project_skills(self):
        chunks = load_guideline_chunks()
        self.assertTrue(chunks)
        skills = set(os.listdir(os.path.join(ROOT, "skills")))
        for chunk in chunks:
            self.assertIn(chunk["id"].split("/", 1)[0], skills)
            self.assertGreater(len(chunk["text"]), 40)
            self.assertNotIn("<end>", chunk["id"])
        self.assertTrue(any(c["id"].startswith("security-review/") for c in chunks))

    def test_load_guideline_chunks_splits_sections_and_drops_front_matter(self):
        with tempfile.TemporaryDirectory() as skills_dir:
            os.makedirs(os.path.join(skills_dir, "demo-skill"))
            with open(os.path.join(skills_dir, "demo-skill", "SKILL.md"), "w", encoding="utf-8") as handle:
                handle.write(
                    "---\nname: demo-skill\ndescription: demo\n---\n"
                    "## Input Validation\nValidate every field received from the client request.\n"
                    "## Short\ntoo short\n"
                    "## Error Handling\nNever swallow exceptions; log them with enough context.\n"
                )
            chunks = load_guideline_chunks(skills_dir)
        self.assertEqual(
            ["demo-skill/input-validation", "demo-skill/error-handling"],
            [c["id"] for c in chunks],
        )
        self.assertFalse(any("name: demo-skill" in c["text"] for c in chunks))

    def test_cosine_similarity(self):
        self.assertAlmostEqual(1.0, cosine([1.0, 2.0], [2.0, 4.0]))
        self.assertAlmostEqual(0.0, cosine([1.0, 0.0], [0.0, 3.0]))
        self.assertAlmostEqual(-1.0, cosine([1.0, 0.0], [-1.0, 0.0]))
        self.assertEqual(0.0, cosine([0.0, 0.0], [1.0, 1.0]))

    def test_retriever_ranks_most_similar_chunk_first(self):
        embedder = _KeywordEmbedder()
        retriever = GuidelineRetriever(embedder, self.CHUNKS)
        self.assertEqual(1, embedder.calls)          # chunks embedded once up front
        hits = retriever.top_k("password = 'abc'  # secret", k=2)
        self.assertEqual(2, len(hits))
        self.assertEqual("security-review/secrets", hits[0][1]["id"])
        self.assertGreaterEqual(hits[0][0], hits[1][0])

    def test_rag_reviewer_puts_retrieved_guidelines_in_payload(self):
        client = _RecordingClient([{"findings": [_finding(3, "SEC-HARDCODED-SECRET", "CWE-798")]}])
        reviewer = RagSingleReviewer(client, GuidelineRetriever(_KeywordEmbedder(), self.CHUNKS), k=2)
        findings = reviewer.review_case({"diff": DIFF, "repository": "demo/repo"},
                                        parse_unified_diff(DIFF))
        payload = client.payloads[0]
        self.assertIn("relevant_review_guidelines", payload)
        self.assertEqual(2, len(payload["relevant_review_guidelines"]))
        sources = [item["source"] for item in payload["relevant_review_guidelines"]]
        self.assertEqual(reviewer.last_retrieved, sources)
        self.assertIn("relevant_review_guidelines", client.systems[0])
        self.assertEqual([("app.py", 3)], [(f.path, f.line) for f in findings])
        self.assertEqual(sources, reviewer.evaluation_execution()["retrieved"])

    def test_self_consistency_keeps_only_majority_findings(self):
        sql = _finding(2, "SEC-SQL-CONCAT", "CWE-89")
        secret = _finding(3, "SEC-HARDCODED-SECRET", "CWE-798")
        noise = _finding(3, "REL-DEBUG-PRINT", "CWE-489", "low")
        base = JsonChatClient("https://llm.invalid/v1", "key", "model", temperature=0.0)
        reviewer = SelfConsistencyReviewer(base, samples=3, temperature=0.9)
        # The reviewer builds its own sampling client at the requested temperature.
        self.assertEqual(0.9, reviewer.client.temperature)
        self.assertEqual(0.0, base.temperature)
        # Replace that client with a fake so no request is sent.
        reviewer.client = _RecordingClient([
            {"findings": [sql, secret]},
            {"findings": [sql, sql]},          # a duplicate within one sample counts once
            {"findings": [sql, noise]},
        ])
        findings = reviewer.review_case({"diff": DIFF, "repository": "demo/repo"},
                                        parse_unified_diff(DIFF))
        self.assertEqual(["SEC-SQL-CONCAT"], [f.rule_id for f in findings])
        self.assertEqual([3, 1, 1], reviewer.last_votes)
        self.assertEqual(3, len(reviewer.client.payloads))
        self.assertEqual(3, reviewer.evaluation_execution()["llm_calls"])

    def test_anchored_reviewer_sends_numbered_added_lines(self):
        client = _RecordingClient([{"findings": [_finding(3, "SEC-HARDCODED-SECRET", "CWE-798"),
                                                 _finding(99, "SEC-SQL-CONCAT", "CWE-89")]}])
        reviewer = LineAnchoredReviewer(client)
        parsed = parse_unified_diff(DIFF)
        findings = reviewer.review_case({"diff": DIFF, "repository": "demo/repo"}, parsed)
        table = client.payloads[0]["added_lines"]
        self.assertEqual([(i.path, i.line, i.content) for i in parsed.added_lines],
                         [(r["path"], r["line"], r["code"]) for r in table])
        self.assertIn("added_lines", client.systems[0])
        # A line that is not an added line is still discarded by the shared parser.
        self.assertEqual([("app.py", 3)], [(f.path, f.line) for f in findings])
        self.assertEqual("single-llm-anchored", reviewer.arm)


# --------------------------------------------------------------------------- mcp_server.py
class McpServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import mcp_server
        except ImportError as exc:          # the MCP SDK is an optional dependency
            raise unittest.SkipTest("mcp package not installed: %s" % exc)
        cls.server = mcp_server

    def test_rules_mode_reports_hardcoded_secret(self):
        diff = "--- a/app.py\n+++ b/app.py\n@@ -0,0 +1 @@\n+api_key = \"sk-live-1234567890\"\n"
        text = self.server.review_diff(diff, mode="rules")
        self.assertIn("1 issue(s) found (mode=rules)", text)
        self.assertIn("app.py:1", text)
        self.assertIn("CWE-798", text)

    def test_unknown_mode_returns_message(self):
        text = self.server.review_diff(DIFF, mode="turbo")
        self.assertIn("Unknown mode", text)
        self.assertIn("rules", text)

    def test_empty_diff_returns_message(self):
        self.assertIn("Empty diff", self.server.review_diff("   ", mode="rules"))

    def test_read_review_skill_rejects_path_traversal(self):
        text = self.server.read_review_skill("../../etc/passwd")
        self.assertIn("Unknown skill", text)
        self.assertNotIn("root:", text)

    def test_read_review_skill_returns_checklist(self):
        text = self.server.read_review_skill("security-review")
        self.assertIn("name:", text)


# --------------------------------------------------------------------------- scripts/make_hard_set.py
def _load_make_hard_set():
    """Import scripts/make_hard_set.py as a module (scripts/ is not a package)."""
    path = os.path.join(ROOT, "scripts", "make_hard_set.py")
    spec = importlib.util.spec_from_file_location("make_hard_set", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# What the labelled line of a risky case must contain, per rule.
BUG_SIGNATURES = {
    "SEC-EVAL": r"\beval\(",
    "SEC-HARDCODED-SECRET": r"=\s*\"pk_live_",
    "SEC-SQL-CONCAT": r"execute\(.*\+",
    "SEC-SUBPROCESS-SHELL": r"shell=True",
    "SEC-PATH-TRAVERSAL": r"os\.path\.join\(self\.export_dir, requested\)",
    "SEC-PICKLE-LOAD": r"pickle\.loads\(",
    "SEC-YAML-LOAD": r"yaml\.load\(",
    "SEC-WEAK-HASH": r"hashlib\.md5\(",
    "SEC-WEAK-RANDOM": r"random\.choice\(",
    "SEC-INSECURE-TEMPFILE": r"tempfile\.mktemp\(",
    "SEC-ASSERT-AUTH": r"^\s*assert\s",
    "SEC-INSECURE-COOKIE": r"secure=False",
    "SEC-OPEN-REDIRECT": r"redirect\(next_url\)",
    "SEC-LOG-FORGING": r"logger\.info\(.*\+",
    "REL-EMPTY-EXCEPT": r"except Exception:",
    "REL-DEBUG-PRINT": r"\bprint\(",
    "REL-UNBOUNDED-RETRY": r"while True:",
    "REL-FLOAT-MONEY": r"float\(",
    "REL-NAIVE-DATETIME": r"datetime\.now\(\)",
    "REL-BLOCKING-ASYNC": r"requests\.get\(",
    "REL-NONATOMIC-WRITE": r"open\(self\.state_path, \"w\"\)",
}


class HardSetGeneratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = _load_make_hard_set()
        with tempfile.TemporaryDirectory() as folder:
            out = os.path.join(folder, "hard.jsonl")
            with mock.patch.object(sys, "argv", ["make_hard_set.py", "--out", out]), \
                    contextlib.redirect_stdout(io.StringIO()):
                cls.module.main()
            with open(out, encoding="utf-8") as handle:
                cls.cases = [json.loads(line) for line in handle]

    def test_generates_sixty_valid_cases(self):
        self.assertEqual(60, len(self.cases))
        self.assertEqual(30, sum(bool(c["expected_findings"]) for c in self.cases))
        for number, case in enumerate(self.cases, 1):
            validate_case(case, number)      # raises ValueError on any schema problem
        self.assertEqual(set(BUG_SIGNATURES), set(self.module.SNIPPETS))

    def test_labelled_line_contains_the_bug(self):
        for case in self.cases:
            for expected in case["expected_findings"]:
                lines = case["after_files"][expected["path"]].splitlines()
                labelled = lines[expected["start_line"] - 1]
                self.assertRegex(labelled, BUG_SIGNATURES[expected["rule_id"]],
                                 "%s: %s" % (case["id"], expected["rule_id"]))

    def test_marker_never_leaks_into_output(self):
        for case in self.cases:
            self.assertNotIn("@@BUG@@", case["diff"])
            for content in case["after_files"].values():
                self.assertNotIn("@@BUG@@", content)

    def test_clean_case_does_not_contain_the_buggy_snippet(self):
        # Clean cases carry a safe look-alike, so the buggy snippet (all of its
        # lines, in order) must not appear in the file. The whole block is
        # compared because some look-alikes keep one line and fix the one before
        # it (e.g. path traversal sanitizes the file name, then opens it).
        mark = self.module.MARK
        for case in self.cases:
            if case["expected_findings"]:
                continue
            rule = case["source"]["lookalike_of"]
            bug_lines, _safe = self.module.SNIPPETS[rule]
            block = [
                part.replace(mark, "").strip()
                for snippet in bug_lines for part in snippet.split("\n")
            ]
            lines = [line.strip() for line in next(iter(case["after_files"].values())).splitlines()]
            windows = [lines[i:i + len(block)] for i in range(len(lines) - len(block) + 1)]
            self.assertNotIn(block, windows, "%s: %s" % (case["id"], rule))

    def test_build_case_is_deterministic_for_a_seed(self):
        first = self.module.build_case(0, "SEC-EVAL", True, self.module.random.Random(1))
        second = self.module.build_case(0, "SEC-EVAL", True, self.module.random.Random(1))
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
