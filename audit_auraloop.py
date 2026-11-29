import ast
import json
import pathlib
import re
import time

ROOT = pathlib.Path(".")
STATE_FILE = ROOT / "data" / "live_band_state.json"

print("=== 1. LIVE TELEMETRY HEARTBEAT CHECK (5s) ===")
if not STATE_FILE.exists():
    print("CRITICAL: data/live_band_state.json DOES NOT EXIST")
else:
    snapshots = []
    for i in range(5):
        st = STATE_FILE.stat()
        try:
            raw = STATE_FILE.read_text(encoding="utf-8")
            data = json.loads(raw)
            hr = data.get("hr", data.get("current_hr", data.get("heart_rate", data.get("bpm"))))
            ts = data.get("timestamp", data.get("ts", data.get("updated_at")))
            cnt = data.get("sample_count", data.get("samples", len(data.get("history", [])) if isinstance(data.get("history"), list) else None))
            print(f"  t+{i}s | mtime={st.st_mtime:.2f} | hr={hr} | ts={ts} | count={cnt} | keys={list(data.keys())[:10]}")
            snapshots.append((st.st_mtime, hr, ts))
        except Exception as exc:
            print(f"  t+{i}s | READ/JSON ERROR: {type(exc).__name__}: {exc}")
        time.sleep(1)
    mtimes = {s[0] for s in snapshots}
    hrs = {s[1] for s in snapshots}
    print(f"  VERDICT: unique_mtimes={len(mtimes)} unique_hrs={len(hrs)}")
    if len(mtimes) <= 1:
        print("  -> FROZEN SOURCE: data/live_band_state.json is NOT being updated by the BLE streamer.")

print("\n=== 2. CODEBASE STATIC VULNERABILITY AUDIT ===")
targets = [
    "app.py",
    "wristband_interface.py",
    "wristband_streamer.py",
    "stream_msfp1045_continuous.py",
    "extractor.py",
    "bayes_engine.py",
    "agent.py",
    "api_bridge.py",
    "stream_ingest.py",
]

for fname in targets:
    p = ROOT / fname
    if not p.exists():
        continue
    src = p.read_text(encoding="utf-8", errors="replace")
    lines = src.splitlines()
    issues = []

    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        print(f"[{fname}] SYNTAX ERROR line {e.lineno}: {e.msg}")
        continue

    # 1. Silent except blocks
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            if len(node.body) == 1 and isinstance(node.body[0], (ast.Pass, ast.Continue, ast.Return)):
                issues.append(f"L{node.lineno}: Silent except swallowing errors ({type(node.body[0]).__name__})")

    # 2. Nested st.button or interactive widgets inside st.fragment
    def _is_st_call(call_node, names):
        return (
            isinstance(call_node, ast.Call)
            and isinstance(call_node.func, ast.Attribute)
            and call_node.func.attr in names
        )

    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            test_has_btn = any(_is_st_call(n, {"button"}) for n in ast.walk(node.test))
            if test_has_btn:
                for sub in node.body:
                    for n in ast.walk(sub):
                        if _is_st_call(n, {"button"}):
                            issues.append(f"L{n.lineno}: Nested st.button inside st.button (will never fire)")

        if isinstance(node, ast.FunctionDef):
            is_frag = any("fragment" in ast.unparse(d) for d in node.decorator_list)
            if is_frag:
                interactive = []
                for n in ast.walk(node):
                    if _is_st_call(n, {"button", "slider", "text_input", "chat_input", "selectbox", "form_submit_button"}):
                        interactive.append(f"{n.func.attr}@L{n.lineno}")
                if interactive:
                    issues.append(f"L{node.lineno}: Fragment '{node.name}' contains interactive widgets: {', '.join(interactive[:8])}")

    # 3. Duplicate widget keys
    keys = re.findall(r'key\s*=\s*["\']([^"\']+)["\']', src)
    seen, dups = set(), set()
    for k in keys:
        if k in seen:
            dups.add(k)
        seen.add(k)
    if dups:
        issues.append(f"Duplicate static widget keys: {sorted(dups)}")

    # 4. Deprecated use_container_width
    ucw = [i + 1 for i, l in enumerate(lines) if "use_container_width" in l]
    if ucw:
        issues.append(f"Deprecated use_container_width at lines {ucw[:10]}")

    # 5. Non-atomic json write on live_band_state.json
    if "live_band_state.json" in src and ("json.dump" in src or "write_text" in src) and "os.replace" not in src:
        issues.append("Non-atomic write to live_band_state.json (Windows read race risk)")

    # 6. HTML div balance check inside app.py
    if fname == "app.py":
        opens = len(re.findall(r"<div\b", src))
        closes = len(re.findall(r"</div>", src))
        if opens != closes:
            issues.append(f"Unbalanced <div> tags: {opens} open vs {closes} close")

    print(f"\n[{fname}] ({len(lines)} lines) -> {len(issues)} issue(s)")
    for item in issues:
        print(f"  - {item}")
