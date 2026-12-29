"""Runs the real server (serve.py) against a scripted model and a stand-in evaluator.

No Docker, network or model key is needed: this tests the harness's control flow, not
engineering ability. Usage: python tests/test_stages.py  (needs bash and requirements.txt)
"""
import asyncio, base64, http.server, json, os, pathlib, shutil, socket, subprocess, sys, tempfile, threading

import websockets

ROOT = pathlib.Path(__file__).resolve().parent.parent
BASH = shutil.which("bash") if os.name != "nt" else r"C:\Program Files\Git\bin\bash.exe"
PY = pathlib.Path(sys.executable).as_posix()

REG = {"deliverables": ["out.json"], "objective": "minimise cost", "requirements": [
    {"id": "R1", "text": "size >= 5", "source": "spec p1", "hard": True, "check": "auto"},
    {"id": "R2", "text": "cost <= 9", "source": "spec p2", "hard": False, "check": "auto"}]}
CHECK = '''import json
d = json.load(open("out.json"))
print(json.dumps({"id": "R1", "pass": d["size"] >= 5, "value": d["size"], "limit": 5}))
print(json.dumps({"id": "R2", "pass": d["cost"] <= 9, "value": d["cost"], "limit": 9}))
'''

def put(path, text):
    return ("bash", f"mkdir -p \"$PLE_WORK\"; cat > {path} <<'EOF'\n{text}\nEOF")

def design(size, cost): return put("out.json", json.dumps({"size": size, "cost": cost}))

REGISTER, CHECKER = put('"$PLE_WORK/register.json"', json.dumps(REG)), put('"$PLE_WORK/check.py"', CHECK)
SOFT = json.loads(json.dumps(REG)); SOFT["requirements"][0]["hard"] = False
say = lambda t: ("say", t)

# worker steps, auditor replies, arm, expected (size, cost), expected final message, log text that must appear
CASES = {
    "base_ends_on_first_answer": ([design(3, 1), say("first")], [], "base", (3, 1), "first", ["PLE-ARM base"]),
    "gate_repairs_failure": ([REGISTER, CHECKER, design(3, 1), say("bad"), design(6, 8), say("fixed")], [], "gate", (6, 8), "fixed",
                             ['"hard_failed": 1', '"hard_failed": 0']),
    "missing_register_is_blocking": ([design(6, 8), say("no register"), REGISTER, CHECKER, say("registered")], [], "gate", (6, 8), "registered",
                                     ['"hard_failed": 0']),
    "downgrade_is_refused": ([REGISTER, CHECKER, design(3, 1), say("bad"), put('"$PLE_WORK/register.json"', json.dumps(SOFT)), say("softened"),
                              REGISTER, design(5, 5), say("restored")], [], "gate", (5, 5), "restored", ['"blocking": 2', '"hard_failed": 0']),
    "audit_finding_is_applied": ([REGISTER, CHECKER, design(5, 9), say("done"), design(7, 7), say("after audit"), say("no change")],
                                 ["1. R1: source says 7"], "audit", (7, 7), "after audit", ['PLE-AUDIT {"pass": false']),
    "bad_optimisation_rolls_back": ([REGISTER, CHECKER, design(6, 8), say("compliant"), design(1, 1),
                                     put('"$PLE_WORK/check.py"', CHECK.replace(">= 5", ">= 0")), say("cheaper")],
                                    ["PASS"], "full", (6, 8), "compliant", ["PLE-ROLLBACK", '"exit_code": 0']),
    # 24.5M tokens a call: after four calls 98M of the 100M are used, so no repair round may start
    "token_cap_ends_cleanly": ([REGISTER, CHECKER, design(3, 1), design(3, 2), say("budget summary"), say("one call too many")], [], "full", (3, 2),
                               "budget summary", ["PLE-BUDGET", '"hard_failed": 1'], 24_500_000),
}

TMP = pathlib.Path(tempfile.mkdtemp(prefix="ple_")); APP = TMP / "app"; (TMP / "bin").mkdir()
STATE = {}  # the running case: worker steps, auditor replies

class Model(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        is_audit = "independent checker" in body["messages"][0]["content"]
        kind, text = say(next(STATE["auditor"])) if is_audit else next(STATE["worker"], say("script ran out"))
        delta = {"role": "assistant", "content": text} if kind == "say" else {"role": "assistant", "tool_calls": [
            {"index": 0, "id": "c1", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": text})}}]}
        chunk = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "fake", "choices": [
            {"index": 0, "delta": delta, "finish_reason": "stop" if kind == "say" else "tool_calls"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": STATE["tokens"], "total_tokens": 10 + STATE["tokens"]}}
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())

def posix(p): return subprocess.run([BASH, "-c", f"cd '{p.as_posix()}' && pwd"], capture_output=True, text=True).stdout.strip()

async def run_case(harness, port, paths, worker, auditor, arm, design_, final, needles, tokens=5):
    app_p, work_p, bin_p = paths; shutil.rmtree(APP, ignore_errors=True); shutil.rmtree(TMP / "work", ignore_errors=True); APP.mkdir()
    STATE.update(worker=iter(worker), auditor=iter(auditor), tokens=tokens); harness.ARM, harness.STAGES = arm, harness.ARMS[arm]
    logs, usage = [], 0
    def sh(cmd, stdin=None):
        r = subprocess.run([BASH, "-c", f'export PATH="{bin_p}:$PATH" PLE_WORK="{work_p}"; cd "{app_p}"; {cmd}'], input=stdin, capture_output=True)
        return r.returncode, r.stdout + r.stderr
    async with websockets.connect(f"ws://127.0.0.1:{port}", max_size=None) as ws:
        await ws.send(json.dumps({"type": "task", "protocol": 1, "session": "t", "instruction": "Size the part.", "workdir": app_p,
                                  "limits": {"agent_timeout_sec": 21600}, "mcp_servers": []}))
        while True:
            m = json.loads(await asyncio.wait_for(ws.recv(), 60)); t = m["type"]; out = None
            if t == "exec":
                code, o = await asyncio.to_thread(sh, m["command"]); out = {"exit_code": code, "output": o.decode("utf8", "replace"), "truncated": False, "timed_out": False}
            elif t == "read_file":
                code, o = await asyncio.to_thread(sh, f'cat "{m["path"]}"')
                out = {"ok": False, "error": o.decode()} if code else {"ok": True, "content_b64": base64.b64encode(o).decode(), "size": len(o), "truncated": False}
            elif t == "write_file":
                data = base64.b64decode(m["content_b64"]); code, o = await asyncio.to_thread(sh, f'mkdir -p "$(dirname "{m["path"]}")"; cat > "{m["path"]}"', data)
                out = {"ok": not code, "size": len(data), "error": o.decode()}
            elif t == "log": logs.append(m["text"])
            elif t == "usage": usage += m["output_tokens"]
            elif t in ("done", "error"): break
            if out is not None: await ws.send(json.dumps({"type": "result", "id": m["id"], **out}))
    got = json.loads((APP / "out.json").read_text()); text = "\n".join(logs)
    problems = [f"ended with {m}"] if t != "done" else []
    if (got["size"], got["cost"]) != design_: problems.append(f"deliverable {got}, expected {design_}")
    if t == "done" and m["final_message"] != final: problems.append(f"final {m['final_message']!r}, expected {final!r}")
    problems += [f"log lacks {n!r}" for n in needles if n not in text]
    if "stage failed" in text: problems.append("a stage raised")
    if not usage: problems.append("no usage reported")
    return problems, text

async def main():
    APP.mkdir(); shim = TMP / "bin" / "python3"; shim.write_text(f'#!/bin/bash\nexec "{PY}" "$@"\n', newline="\n"); os.chmod(shim, 0o755)
    paths = posix(APP), posix(TMP) + "/work", posix(TMP / "bin")
    model = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Model); threading.Thread(target=model.serve_forever, daemon=True).start()
    os.environ.update(PLE_WORK=paths[1], MODEL_NAME="fake", MODEL_API_KEY="none", MODEL_BASE_URL=f"http://127.0.0.1:{model.server_port}/v1")
    sys.path.insert(0, str(ROOT)); import harness, taskbridge
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    server = asyncio.create_task(taskbridge.serve_forever(harness.solve, port)); await asyncio.sleep(1); bad = 0
    names = sys.argv[1:] or list(CASES)
    for name in names:
        try: problems, text = await run_case(harness, port, paths, *CASES[name])
        except Exception as exc: problems, text = [repr(exc)], ""
        bad += bool(problems); print(("FAIL " if problems else "ok   ") + name, flush=True); [print("     ", p) for p in problems]
        if problems: print("      log:", text[-1500:].replace("\n", "\n           "), flush=True)
    server.cancel(); shutil.rmtree(TMP, ignore_errors=True); print(f"{len(names) - bad}/{len(names)} passed"); return bad

if __name__ == "__main__":
    sys.exit(1 if asyncio.run(main()) else 0)
