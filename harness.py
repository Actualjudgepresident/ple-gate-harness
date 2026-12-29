# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Gate-first harness: no answer leaves until every hard requirement is checked.

PLE scores a design item as s = 0.4p + 0.6*G*O'. G is 0 if any one hard
constraint fails, so a 95%-right design is capped at 0.4. The agent loop
(loop.py, Google's custom-openai sample) decides for itself when it is done.
This file takes that decision away from the model:

1. Register: the model lists every requirement with its source, hard or soft.
2. Gate:     the harness runs the model's checker on the files on disk and sends
             failures back. A hard requirement cannot be dropped or downgraded
             silently.
3. Audit:    a fresh context that never saw the worker's reasoning looks for
             missing requirements and for checks that cannot fail.
4. Improve:  only once the gate is green is cost optimised, and a change that
             breaks the frozen gate is rolled back.

HARNESS_ARM selects the ablation arm: base | register | gate | audit | full.
"""

import json
import os
import posixpath
import shlex
import time

import loop
import openai
import taskbridge

ARMS = {
    "base": set(),
    "register": {"register"},
    "gate": {"register", "gate"},
    "audit": {"register", "gate", "audit"},
    "full": {"register", "gate", "audit", "improve"},
}
ARM = os.environ.get("HARNESS_ARM", "full")
STAGES = ARMS[ARM]
WORK = os.environ.get("PLE_WORK", "/tmp/ple")
REGISTER, CHECKER, SNAPSHOT = (
    f"{WORK}/register.json", f"{WORK}/check.py", f"{WORK}/snapshot")
GATE_ROUNDS = 4
# Seconds that must be left to start a repair round, the audit, or the
# improvement round.
MIN_REPAIR, MIN_AUDIT, MIN_IMPROVE = 600, 1500, 2400
CHECK_TIMEOUT = 600
MIN_TOKENS = loop.TOKEN_CAP // 10  # tokens that must be left to start a stage

REGISTER_PROMPT = f"""

Requirement register (do this before any design work):
- Read every file that can carry a requirement, then write {REGISTER}:
  {{{{"deliverables": ["/absolute/path", ...], "objective": "what to minimise or maximise, or null",
    "requirements": [{{{{"id": "R1", "text": "...", "source": "file + sheet/page/cell, or code clause",
    "hard": true, "check": "auto"}}}}]}}}}
- hard = safety, code compliance, physical feasibility, anything the task says must hold, and the required path and \
format of each file. When unsure, mark it hard.
- One requirement per row. A limit that applies to 30 items is one row whose check covers all 30.
- Where two documents disagree, add a row that says which revision governs and why.
- Use "check": "manual" only for judgement or for actions in the task's own apps, and add "evidence": where a \
reviewer can see it is met.
- Write {CHECKER} (python3). It re-opens the deliverable files from disk, never your intermediate variables, \
recomputes each auto requirement from the source data, and prints one JSON object per line: \
{{{{"id": "R1", "pass": true, "value": "worst case found", "limit": "limit with units"}}}}.
- Do not optimise anything until all hard rows pass."""

AUDITOR = """You are the independent checker on an engineering task in a Linux container (bash starts in {workdir}; \
about {minutes} minutes are left in total).{mcp} You see the task, the register of requirements and the checker script, but not the \
designer's reasoning. Do not create or change any file outside /tmp/audit. Work from the source files:
1. Look for requirements in the task or its files that the register misses, or marks soft when they are hard.
2. Look for checks that cannot fail: they test a constant, read an intermediate file, or repeat the designer's formula.
3. Recompute the three hard results you trust least by a different route, from the source data and with units.
Reply PASS and nothing else if you find no defect. Otherwise reply with a numbered list. Each item gives the \
requirement, the source location, your value and the designer's value. Leave out style remarks."""

FULL_SUMMARY = (
    " When that is done, answer without calling a tool. Give the complete final"
    " summary of all deliverables, as if this were your first answer."
)


class Auditor(loop.Agent):
  """A fresh conversation with read tools and no access to the task's apps."""

  system = AUDITOR

  def __init__(self, session, brief):
    super().__init__(session)
    self.brief = brief
    names = {"bash", "read_file"}
    self.tools = [t for t in self.tools if t["function"]["name"] in names]

  async def connect_mcp(self):
    return (
        " The task's own apps are not visible to you; do not report that as a"
        " defect." if self.session.mcp_servers else "")

  async def start(self):
    await super().start()
    self.messages[1]["content"] += self.brief


class Gate:
  """Runs the register's checks and remembers which requirements were hard."""

  def __init__(self, session):
    self.session = session
    self.hard = {}  # id -> text of every requirement ever marked hard
    self.deliverables = []
    self.objective = None
    self.available = True
    self.runs = 0

  async def register(self):
    """Returns (rows, problems) from the register on disk."""
    try:
      data = json.loads(await self.session.read_file(REGISTER))
      rows = data["requirements"]
      if not rows or not all(isinstance(r, dict) and r.get("id") for r in rows):
        raise ValueError("requirements must be a non-empty list of objects with an id")
      files = data.get("deliverables") or []
      if not files or not all(isinstance(f, str) for f in files):
        raise ValueError("deliverables must list the path of every output file")
    except taskbridge.TaskError as exc:
      return [], [f"{REGISTER} cannot be read: {exc}"]
    except (ValueError, KeyError, TypeError) as exc:
      return [], [f"{REGISTER} is not valid: {exc}"]
    self.deliverables = [
        posixpath.join(self.session.workdir, f) for f in files]
    self.objective = data.get("objective")
    rows = {str(r["id"]): r for r in rows}
    problems = []
    for rid, text in self.hard.items():
      row = rows.get(rid)
      if (row is None or not row.get("hard")) and not (row or {}).get("waiver"):
        problems.append(
            f"{rid} was hard and has been removed or downgraded ({text})."
            ' Restore it, or keep the row and add "waiver" with the document'
            " that overrides it.")
    for rid, row in rows.items():
      if row.get("hard"):
        self.hard.setdefault(rid, str(row.get("text"))[:200])
      if not row.get("source"):
        problems.append(f"{rid} has no source.")
      if row.get("check") == "manual" and not row.get("evidence"):
        problems.append(f"{rid} is a manual check without evidence.")
    if not any(r.get("hard") for r in rows.values()):
      problems.append("No requirement is marked hard.")
    return rows, problems

  async def check(self, checker=CHECKER, rows=None):
    """Returns (blocking, advisory) problem lists for the files on disk.

    `checker` and `rows` let the improvement round use the frozen copies, so
    the model cannot pass by editing its own test.
    """
    self.runs += 1
    problems = []
    if rows is None:
      rows, problems = await self.register()
      if not rows:
        return problems, []
    for path in self.deliverables:
      q = shlex.quote(path)
      found = await self.session.exec(
          f'if [ -d {q} ]; then [ -n "$(find {q} -type f -size +0 | head -1)" ];'
          f" else [ -s {q} ]; fi")
      if found["exit_code"]:
        problems.append(f"Deliverable {path} is missing or empty.")
    run = await self.session.exec(f"python3 {checker}", CHECK_TIMEOUT)
    if run["exit_code"] == 127:  # no python3 in this task's container
      self.available = False
      return problems, []
    results = {}
    for line in run["output"].splitlines():
      try:
        item = json.loads(line)
        results[str(item["id"])] = item
      except (ValueError, KeyError, TypeError):
        continue
    if run["exit_code"]:
      problems.append(
          f"{CHECKER} exited with code {run['exit_code']}:"
          f" {run['output'][-800:]}")
    advisory, failed = [], 0
    for rid, row in rows.items():
      if row.get("waiver") or row.get("check") == "manual":
        continue
      item = results.get(rid)
      if item is not None and item.get("pass") is True:
        continue
      what = (
          f"{rid} was not checked" if item is None else
          f"{rid} FAILS: value {item.get('value')}, limit {item.get('limit')}")
      hard = bool(row.get("hard"))
      failed += hard
      (problems if hard else advisory).append(
          f"{what} - {str(row.get('text'))[:200]} [{row.get('source')}]")
    await self.session.log("PLE-GATE " + json.dumps({
        "run": self.runs, "requirements": len(rows),
        "hard": sum(bool(r.get("hard")) for r in rows.values()),
        "hard_failed": failed, "soft_failed": len(advisory),
        "blocking": len(problems)}))
    return problems, advisory


def report(problems, advisory):
  """Formats gate problems as the message sent back to the model."""
  text = (
      "The acceptance gate is closed. The harness ran your checker on the files"
      " on disk and found:\n"
      + "\n".join(f"- {p}" for p in problems[:30]))
  if len(problems) > 30:
    text += f"\n- ... and {len(problems) - 30} more"
  if advisory:
    text += "\nSoft, fix if cheap:\n" + "\n".join(f"- {a}" for a in advisory[:10])
  return text + (
      "\nFind the cause in the design or in the source reading. Change a check"
      " only if the check itself is wrong, and say why." + FULL_SUMMARY)


def enough(session, seconds):
  """Whether time and tokens remain for another stage."""
  if loop.tokens_left(session) < MIN_TOKENS:
    return False
  left = session.time_left()
  return left is None or left > seconds


async def repair(session, agent, gate, answer):
  """Sends gate failures back until the gate opens, rounds or time run out."""
  for _ in range(GATE_ROUNDS):
    problems, advisory = await gate.check()
    if not problems or not gate.available:
      return answer, not problems
    if not enough(session, MIN_REPAIR):
      break
    answer = await agent.follow_up(report(problems, advisory)) or answer
  problems, _ = await gate.check()
  return answer, not problems


async def audit(session, agent, answer):
  """Has a fresh context attack the register and the checker."""
  files = []
  for path in (REGISTER, CHECKER):
    text = (await session.read_file(path)).decode("utf-8", "replace")
    files.append(f"\n\n--- {path} ---\n{loop.clip(text, 40_000)}")
  verdict = await Auditor(session, "".join(files)).run()
  session.final_message = answer  # the auditor's reply is not the answer
  passed = verdict.strip().strip("*.").upper() == "PASS"
  await session.log(
      "PLE-AUDIT " + json.dumps({"pass": passed, "report": verdict[:2000]}))
  if passed or not verdict.strip():
    return answer
  return await agent.follow_up(
      "An independent checker who has not seen your reasoning reports the"
      " points below. Check each one against the source files. Where it is"
      " right, fix the deliverable, the register and the checker. Where it is"
      f" wrong, keep your work.\n\n{verdict}\n\n{FULL_SUMMARY}") or answer


async def improve(session, agent, gate, answer):
  """One optimisation round; rolls back if the frozen gate no longer passes."""
  rows, _ = await gate.register()
  objective, files = gate.objective, list(gate.deliverables)
  if not objective or not rows:
    return answer
  checker = await session.read_file(CHECKER)
  paths = " ".join(shlex.quote(p) for p in files)
  saved = await session.exec(
      f"rm -rf {SNAPSHOT} && mkdir -p {SNAPSHOT} && cp -a --parents {paths}"
      f" {SNAPSHOT}/")
  if saved["exit_code"]:
    await session.log(f"improve skipped, no snapshot: {saved['output'][:300]}")
    return answer
  better = await agent.follow_up(
      "The gate is open: every hard requirement passes. A merely compliant"
      f" design earns little for its objective, which is: {objective}. Find the"
      " items that drive it, compute a bound or the cheapest feasible option"
      " for each, and improve the design without breaking any requirement. If"
      " it is already at the bound, change nothing." + FULL_SUMMARY)
  frozen = f"{WORK}/check_frozen.py"
  await session.write_file(frozen, checker)
  gate.deliverables = files
  problems, _ = await gate.check(frozen, rows)
  if not problems:
    return better or answer
  undo = "; ".join(
      f"if [ -d {SNAPSHOT}{q} ]; then cp -a {SNAPSHOT}{q}/. {q}/;"
      f" else cp -a {SNAPSHOT}{q} {q}; fi" for q in map(shlex.quote, files))
  undone = await session.exec(undo)
  session.final_message = answer
  await session.log("PLE-ROLLBACK " + json.dumps(
      {"exit_code": undone["exit_code"], "problems": problems[:5]}))
  return answer


async def solve(session):
  """Runs the selected arm on `session` and returns the final answer."""
  minutes = float(os.environ.get("TASK_MINUTES") or 0)
  if minutes:  # a shorter limit, for dev runs on machines with a job limit
    limit = time.monotonic() + 60 * minutes
    session.deadline = min(session.deadline or limit, limit)
  agent = loop.Agent(session)
  if "register" in STAGES:
    agent.system = loop.SYSTEM + REGISTER_PROMPT
  await session.log(f"PLE-ARM {ARM} model {loop.MODEL} effort {loop.EFFORT}")
  answer = await agent.run()
  # A fault in a later stage must not cost the work already delivered.
  try:
    if "gate" in STAGES:
      gate = Gate(session)
      answer, is_open = await repair(session, agent, gate, answer)
      if "audit" in STAGES and gate.available and enough(session, MIN_AUDIT):
        answer = await audit(session, agent, answer)
        answer, is_open = await repair(session, agent, gate, answer)
      if "improve" in STAGES and is_open and enough(session, MIN_IMPROVE):
        answer = await improve(session, agent, gate, answer)
  except (taskbridge.TaskError, openai.OpenAIError, loop.OutOfTime,
          loop.CutOff, ValueError, KeyError) as exc:
    await session.log(f"stage failed: {type(exc).__name__}: {str(exc)[:300]}")
  session.final_message = answer
  return answer
