"""Critic's Choice as an MCP server ("bag of tools").

Follows the pattern from the CSYE 7380 MCP lecture (trial_server.py): create an
MCPServer, decorate plain Python functions with @mcp.tool(), and let any MCP
client (Claude Desktop, an agent notebook, ...) discover and call them.

The docstring of every tool is what the client model reads when deciding
whether to call it, so each one says plainly what goes in and what comes out.

Run:   python mcp_server.py            (speaks MCP over stdio)
Needs: GEMINI_API_KEY in the environment for the "single" and "agentic" modes.
       CRITICS_CHOICE_MODEL optionally overrides the model name.
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mcp.server.mcpserver import MCPServer  # noqa: E402

from evoagent.diff_parser import parse_unified_diff  # noqa: E402
from evoagent.evaluation_v2 import experiment_reviewer_factories  # noqa: E402
from evoagent.llm import JsonChatClient  # noqa: E402
from evoagent.reviewer import LocalRuleReviewer  # noqa: E402

GEMINI_OPENAI_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
SKILLS_DIR = os.path.join(ROOT, "skills")
MAX_DIFF_CHARS = 200_000          # refuse absurdly large inputs instead of burning tokens

# mode name exposed to clients -> internal ablation arm
MODE_TO_ARM = {
    "single": "single-llm",        # one LLM call, no rules, no critic
    "agentic": "full-agentic",     # lead + security + correctness workers + critic
}

mcp = MCPServer("critics-choice")


def _model_name() -> str:
    return os.environ.get("CRITICS_CHOICE_MODEL", DEFAULT_MODEL)


def _llm_reviewer(arm: str):
    """Build an LLM-backed reviewer for one arm; key comes only from the environment."""
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set; use mode='rules' or set the key.")
    model = _model_name()
    client = JsonChatClient(GEMINI_OPENAI_URL, api_key, model, provider="custom", timeout=120)
    return experiment_reviewer_factories(client, 240)[arm](model, 12000)


def _format_findings(findings, mode: str) -> str:
    """Render findings as short Markdown that a chat client can show directly."""
    if not findings:
        return "No issues found (mode=%s)." % mode
    lines = ["%d issue(s) found (mode=%s):" % (len(findings), mode), ""]
    for i, f in enumerate(findings, 1):
        d = f.to_dict() if hasattr(f, "to_dict") else dict(f)
        lines.append("%d. [%s] %s — %s:%s" % (
            i, d.get("severity", "?"), d.get("title") or d.get("rule_id"),
            d.get("path"), d.get("line")))
        if d.get("cwe"):
            lines.append("   CWE: %s" % d["cwe"])
        if d.get("evidence"):
            lines.append("   evidence: %s" % str(d["evidence"]).strip()[:200])
        if d.get("fix"):
            lines.append("   fix: %s" % str(d["fix"]).strip()[:300])
    return "\n".join(lines)


@mcp.tool()
def review_diff(diff: str, mode: str = "agentic") -> str:
    """Review a unified git diff (the text of `git diff`) for security and reliability bugs.

    mode: "rules"   = fast pattern rules, no LLM, free;
          "single"  = one LLM call;
          "agentic" = lead + security + correctness agents, then a critic that
                      challenges every finding (slowest, fewest false alarms).
    Returns a numbered list of issues with severity, file:line, CWE, evidence and a fix.
    """
    if not diff or not diff.strip():
        return "Empty diff: paste the output of `git diff`."
    if len(diff) > MAX_DIFF_CHARS:
        return "Diff too large (%d chars, limit %d)." % (len(diff), MAX_DIFF_CHARS)
    mode = (mode or "agentic").strip().lower()
    parsed = parse_unified_diff(diff)
    if mode == "rules":
        return _format_findings(LocalRuleReviewer().review(diff, parsed), mode)
    if mode not in MODE_TO_ARM:
        return "Unknown mode %r; use rules, single or agentic." % mode
    # The ablation reviewers expect an evaluation "case"; wrap the raw diff in one.
    case = {"id": "mcp", "repository": "mcp/adhoc", "pull_request": 0, "diff": diff}
    try:
        reviewer = _llm_reviewer(MODE_TO_ARM[mode])
        findings = reviewer.review_case(case, parsed)
    except Exception as exc:  # report the cause to the client instead of a bare tool error
        return "Review failed (%s: %s). Try mode='rules', or retry later." % (
            type(exc).__name__, str(exc)[:500])
    return _format_findings(findings, mode)


def _read_skill(name: str) -> str:
    path = os.path.join(SKILLS_DIR, name, "SKILL.md")
    with open(path, "r", encoding="utf-8") as handle:
        return handle.read()


@mcp.tool()
def list_review_skills() -> str:
    """List the review checklists ("skills") the agents can use, one per line: name — when to use it."""
    lines = []
    for name in sorted(os.listdir(SKILLS_DIR)):
        try:
            text = _read_skill(name)
        except OSError:
            continue
        desc = next((ln.split(":", 1)[1].strip() for ln in text.splitlines()
                     if ln.startswith("description:")), "")
        lines.append("%s — %s" % (name, desc))
    return "\n".join(lines) or "No skills installed."


@mcp.tool()
def read_review_skill(name: str) -> str:
    """Return the full checklist text of one review skill, e.g. name="security-review"."""
    safe = os.path.basename(name.strip())          # no path traversal out of skills/
    try:
        return _read_skill(safe)
    except OSError:
        return "Unknown skill %r. Call list_review_skills first." % name


if __name__ == "__main__":
    mcp.run()
