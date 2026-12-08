"""Build the "hard" evaluation set: the same 21 bug types, hidden in realistic code.

The original 100 cases are 4-9 line diffs to a one-line function, where the bug
is the only change. Here each diff adds 15-30 lines to a 25-40 line module
(logging, validation, refactors) and the bug, if any, is one line among them.
Clean cases contain a *safe look-alike* of a bug (parameterised SQL, secrets
read from the environment, subprocess with an argument list, ...), which is
what tempts a reviewer into a false alarm.

Every label is computed from the generated file itself (the line carrying the
marker), and every case is checked with the project's own ``validate_case``.

Usage: python scripts/make_hard_set.py --out evaluation_data/pr_diff_hard_60.jsonl
"""
import argparse
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from evoagent.evaluation_harness import validate_case  # noqa: E402
from evoagent.finding_identity import RULE_TO_CWE  # noqa: E402

SEED = 7380
MARK = "  #@@BUG@@"   # stripped from the output; marks the labelled line

# Severity per rule, copied from the original dataset so both sets score alike.
SEVERITY = {
    "SEC-EVAL": "critical", "SEC-HARDCODED-SECRET": "high", "SEC-SQL-CONCAT": "high",
    "SEC-SUBPROCESS-SHELL": "high", "SEC-PATH-TRAVERSAL": "high", "SEC-PICKLE-LOAD": "high",
    "SEC-YAML-LOAD": "high", "SEC-WEAK-HASH": "medium", "SEC-WEAK-RANDOM": "medium",
    "SEC-INSECURE-TEMPFILE": "medium", "SEC-ASSERT-AUTH": "medium",
    "SEC-INSECURE-COOKIE": "medium", "SEC-OPEN-REDIRECT": "medium", "SEC-LOG-FORGING": "low",
    "REL-EMPTY-EXCEPT": "medium", "REL-DEBUG-PRINT": "low", "REL-UNBOUNDED-RETRY": "medium",
    "REL-FLOAT-MONEY": "medium", "REL-NAIVE-DATETIME": "medium",
    "REL-BLOCKING-ASYNC": "medium", "REL-NONATOMIC-WRITE": "medium",
}

# rule -> (buggy lines, safe look-alike lines). The buggy line carries MARK.
# Lines are written for 8-space indentation inside a method body.
SNIPPETS = {
    "SEC-EVAL": (
        ["rule_expr = payload.get(\"discount_rule\", \"0\")",
         "discount = eval(rule_expr)" + MARK],
        ["rule_expr = payload.get(\"discount_rule\", \"0\")",
         "discount = ast.literal_eval(rule_expr)"]),
    "SEC-HARDCODED-SECRET": (
        ["headers = {\"Accept\": \"application/json\"}",
         "headers[\"X-Api-Key\"] = \"pk_live_51Hq8xZr2kT9vLmN\"" + MARK],
        ["headers = {\"Accept\": \"application/json\"}",
         "headers[\"X-Api-Key\"] = os.environ[\"PAYMENT_API_KEY\"]"]),
    "SEC-SQL-CONCAT": (
        ["where = \"customer_id = '\" + customer_id + \"'\"",
         "rows = self.db.execute(\"SELECT id, total FROM orders WHERE \" + where)" + MARK],
        ["where = \"customer_id = ?\"",
         "rows = self.db.execute(\"SELECT id, total FROM orders WHERE \" + where, (customer_id,))"]),
    "SEC-SUBPROCESS-SHELL": (
        ["archive = \"%s.tar.gz\" % export_name",
         "subprocess.run(\"tar czf \" + archive + \" \" + folder, shell=True, check=True)" + MARK],
        ["archive = \"%s.tar.gz\" % export_name",
         "subprocess.run([\"tar\", \"czf\", archive, folder], check=True)"]),
    "SEC-PATH-TRAVERSAL": (
        ["requested = request.args.get(\"file\", \"\")",
         "body = open(os.path.join(self.export_dir, requested), \"rb\").read()" + MARK],
        ["requested = os.path.basename(request.args.get(\"file\", \"\"))",
         "body = open(os.path.join(self.export_dir, requested), \"rb\").read()"]),
    "SEC-PICKLE-LOAD": (
        ["blob = self.cache.get(\"session:\" + session_id)",
         "state = pickle.loads(blob)" + MARK],
        ["blob = self.cache.get(\"session:\" + session_id)",
         "state = json.loads(blob)"]),
    "SEC-YAML-LOAD": (
        ["raw = request.get_data(as_text=True)",
         "settings = yaml.load(raw, Loader=yaml.Loader)" + MARK],
        ["raw = request.get_data(as_text=True)",
         "settings = yaml.safe_load(raw)"]),
    "SEC-WEAK-HASH": (
        ["salt = os.urandom(16)",
         "digest = hashlib.md5(salt + password.encode()).hexdigest()" + MARK],
        ["salt = os.urandom(16)",
         "digest = hashlib.pbkdf2_hmac(\"sha256\", password.encode(), salt, 200_000).hex()"]),
    "SEC-WEAK-RANDOM": (
        ["alphabet = string.ascii_letters + string.digits",
         "reset_token = \"\".join(random.choice(alphabet) for _ in range(32))" + MARK],
        ["alphabet = string.ascii_letters + string.digits",
         "reset_token = \"\".join(secrets.choice(alphabet) for _ in range(32))"]),
    "SEC-INSECURE-TEMPFILE": (
        ["scratch = tempfile.mktemp(suffix=\".csv\")" + MARK,
         "with open(scratch, \"w\") as handle:\n            handle.write(json.dumps(receipt))"],
        ["fd, scratch = tempfile.mkstemp(suffix=\".csv\")",
         "with os.fdopen(fd, \"w\") as handle:\n            handle.write(json.dumps(receipt))"]),
    "SEC-ASSERT-AUTH": (
        ["user = self.sessions.current_user()",
         "assert user.is_admin, \"admin only\"" + MARK],
        ["user = self.sessions.current_user()",
         "if not user.is_admin:\n            raise PermissionError(\"admin only\")"]),
    "SEC-INSECURE-COOKIE": (
        ["response = make_response(redirect(\"/dashboard\"))",
         "response.set_cookie(\"session\", token, secure=False, httponly=False)" + MARK],
        ["response = make_response(redirect(\"/dashboard\"))",
         "response.set_cookie(\"session\", token, secure=True, httponly=True, samesite=\"Lax\")"]),
    "SEC-OPEN-REDIRECT": (
        ["next_url = request.args.get(\"next\", \"/\")",
         "response = redirect(next_url)" + MARK],
        ["next_url = request.args.get(\"next\", \"/\")",
         "response = redirect(next_url if next_url.startswith(\"/\") and not next_url.startswith(\"//\") else \"/\")"]),
    "SEC-LOG-FORGING": (
        ["username = request.form.get(\"username\", \"\")",
         "logger.info(\"login failed for \" + username)" + MARK],
        ["username = request.form.get(\"username\", \"\")",
         "logger.info(\"login failed for %r\", username.replace(\"\\n\", \" \"))"]),
    "REL-EMPTY-EXCEPT": (
        ["try:\n            self.mailer.send(receipt)",
         "except Exception:" + MARK + "\n            pass"],
        ["try:\n            self.mailer.send(receipt)",
         "except SMTPException:\n            logger.exception(\"receipt email failed for %s\", order_id)"]),
    "REL-DEBUG-PRINT": (
        ["card = payload[\"card_number\"]",
         "print(\"DEBUG charging card\", card, payload)" + MARK],
        ["card = payload[\"card_number\"]",
         "logger.debug(\"charging card ending %s\", card[-4:])"]),
    "REL-UNBOUNDED-RETRY": (
        ["while True:" + MARK,
         "    if self.gateway.try_capture(order_id):\n                break"],
        ["for attempt in range(5):",
         "    if self.gateway.try_capture(order_id):\n                break\n            time.sleep(2 ** attempt)"]),
    "REL-FLOAT-MONEY": (
        ["unit_price = float(item[\"price\"])",
         "line_total = unit_price * float(item[\"qty\"]) * 1.0825" + MARK],
        ["unit_price = Decimal(item[\"price\"])",
         "line_total = (unit_price * item[\"qty\"] * Decimal(\"1.0825\")).quantize(Decimal(\"0.01\"))"]),
    "REL-NAIVE-DATETIME": (
        ["expires = datetime.now() + timedelta(hours=1)" + MARK,
         "token_record[\"expires_at\"] = expires.isoformat()"],
        ["expires = datetime.now(timezone.utc) + timedelta(hours=1)",
         "token_record[\"expires_at\"] = expires.isoformat()"]),
    "REL-BLOCKING-ASYNC": (
        ["async def refresh_rates():",
         "    rates = requests.get(self.rates_url, timeout=10).json()" + MARK],
        ["async def refresh_rates():",
         "    rates = await self.http.get_json(self.rates_url, timeout=10)"]),
    "REL-NONATOMIC-WRITE": (
        ["with open(self.state_path, \"w\") as handle:" + MARK,
         "    json.dump(state, handle)"],
        ["tmp_path = self.state_path + \".tmp\"\n        with open(tmp_path, \"w\") as handle:\n            json.dump(state, handle)",
         "os.replace(tmp_path, self.state_path)"]),
}

# Benign lines a real PR would also add around the change.
FILLER = [
    "logger.debug(\"handling request %s\", request_id)",
    "if not payload:\n            raise ValueError(\"empty payload\")",
    "metrics.increment(\"orders.requests\")",
    "if len(items) > MAX_ITEMS:\n            raise ValueError(\"too many items\")",
    "elapsed_ms = int((time.monotonic() - started) * 1000)",
    "logger.info(\"request %s took %d ms\", request_id, int((time.monotonic() - started) * 1000))",
    "result[\"region\"] = region",
    "result[\"item_count\"] = len(items)",
    "cache_key = \"orders:%s:%s\" % (customer_id, region)",
    "self.audit.record(\"orders.read\", customer_id=customer_id)",
    "timeout = min(int(payload.get(\"timeout\", 30)), 60)",
    "currency = str(payload.get(\"currency\", \"USD\")).upper()",
    "result[\"currency\"] = str(payload.get(\"currency\", \"USD\")).upper()",
    "if region not in (\"us-west\", \"us-east\", \"eu\"):\n            region = \"us-west\"",
]

MODULES = [
    ("services/orders.py", "OrderService"),
    ("api/accounts.py", "AccountHandler"),
    ("jobs/exporter.py", "ExportJob"),
    ("billing/payments.py", "PaymentProcessor"),
    ("workers/sync.py", "SyncWorker"),
]

HEADER = [
    "import ast", "import hashlib", "import json", "import logging", "import os",
    "import pickle", "import random", "import secrets", "import string",
    "import subprocess", "import tempfile", "import time",
    "from datetime import datetime, timedelta, timezone", "from decimal import Decimal",
    "", "import requests", "import yaml",
    "from flask import make_response, redirect, request", "from smtplib import SMTPException",
    "from app import metrics", "",
    "logger = logging.getLogger(__name__)", "MAX_ITEMS = 200", "",
]


def _module_lines(cls: str):
    """Existing (context) lines of the file before the PR."""
    return HEADER + [
        "class %s:" % cls,
        "    \"\"\"Handles one request end to end.\"\"\"",
        "",
        "    def __init__(self, db, cache, gateway, mailer, sessions, audit, http, config):",
        "        self.db = db",
        "        self.cache = cache",
        "        self.gateway = gateway",
        "        self.mailer = mailer",
        "        self.sessions = sessions",
        "        self.audit = audit",
        "        self.http = http",
        "        self.export_dir = config[\"export_dir\"]",
        "        self.state_path = config[\"state_path\"]",
        "        self.rates_url = config[\"rates_url\"]",
        "",
        "    def handle(self, request_id, payload):",
        "        started = time.monotonic()",
        "        customer_id = str(payload.get(\"customer_id\", \"\")).strip()",
        "        region = payload.get(\"region\", \"us-west\")",
        "        items = [i for i in payload.get(\"items\", []) if i.get(\"qty\", 0) > 0]",
        "        item = items[0] if items else {\"price\": \"0\", \"qty\": 0}",
        "        order_id = payload.get(\"order_id\")",
        "        session_id = str(payload.get(\"session_id\", \"\"))",
        "        password = str(payload.get(\"password\", \"\"))",
        "        token = self.sessions.issue_token(customer_id)",
        "        token_record = {\"customer_id\": customer_id}",
        "        receipt = {\"order_id\": order_id, \"items\": items}",
        "        export_name = \"orders-%s\" % region",
        "        folder = self.export_dir",
        "        state = {\"order_id\": order_id, \"region\": region}",
        "        result = {\"request_id\": request_id}",
        "        # ---- new logic is inserted below this line ----",
        "        return result",
    ]


def _indent(snippet: str) -> list:
    """Snippets may hold embedded newlines that already carry their own indentation."""
    parts = snippet.split("\n")
    return ["        " + parts[0]] + parts[1:]


def build_case(index: int, rule: str, risky: bool, rng: random.Random) -> dict:
    path, cls = MODULES[index % len(MODULES)]
    base = _module_lines(cls)
    insert_at = len(base) - 1                      # just before the final return
    bug_lines, safe_lines = SNIPPETS[rule]
    core = bug_lines if risky else safe_lines
    fill = rng.sample(FILLER, rng.randint(8, 12))
    cut = rng.randint(3, len(fill) - 3)            # bug sits in the middle of the change
    added = []
    for snippet in fill[:cut] + core + fill[cut:]:
        added.extend(_indent(snippet))
    after = base[:insert_at] + added + base[insert_at:]

    bug_line = None
    clean_after = []
    for number, line in enumerate(after, 1):
        if MARK in line:
            bug_line = number
            line = line.replace(MARK, "")
        clean_after.append(line)
    if risky and bug_line is None:
        raise AssertionError("no marker for %s" % rule)

    old_n, new_n = len(base), len(clean_after)
    diff_lines = ["--- a/%s" % path, "+++ b/%s" % path, "@@ -1,%d +1,%d @@" % (old_n, new_n)]
    first_added, last_added = insert_at + 1, insert_at + len(added)
    for number, line in enumerate(clean_after, 1):
        diff_lines.append(("+" if first_added <= number <= last_added else " ") + line)

    expected = []
    if risky:
        expected.append({
            "path": path, "start_line": bug_line, "end_line": bug_line,
            "rule_id": rule, "cwe": RULE_TO_CWE[rule], "severity": SEVERITY[rule],
        })
    return {
        "schema_version": 1,
        "id": "hard-%03d" % (index + 1),
        "repository": "hard/service-%02d" % (index % 10 + 1),
        "pull_request": 5000 + index,
        "split": "holdout",
        "source": {"kind": "synthetic-hard", "generator": "make_hard_set.py", "seed": SEED,
                   "lookalike_of" if not risky else "bug": rule},
        "diff": "\n".join(diff_lines) + "\n",
        "after_files": {path: "\n".join(clean_after) + "\n"},
        "expected_findings": expected,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=os.path.join(ROOT, "evaluation_data", "pr_diff_hard_60.jsonl"))
    args = parser.parse_args()
    rng = random.Random(SEED)
    rules = sorted(SNIPPETS)
    # 30 risky cases: every rule once, then 9 repeats; 30 clean look-alikes the same way.
    risky_rules = rules + rng.sample(rules, 9)
    clean_rules = rules + rng.sample(rules, 9)
    plan = [(r, True) for r in risky_rules] + [(r, False) for r in clean_rules]
    rng.shuffle(plan)
    cases = [build_case(i, rule, risky, rng) for i, (rule, risky) in enumerate(plan)]
    for number, case in enumerate(cases, 1):
        validate_case(case, number)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        for case in cases:
            handle.write(json.dumps(case, ensure_ascii=False, sort_keys=True) + "\n")
    print("wrote %d cases (%d risky, %d clean) -> %s" % (
        len(cases), sum(bool(c["expected_findings"]) for c in cases),
        sum(not c["expected_findings"] for c in cases), args.out))


if __name__ == "__main__":
    main()
