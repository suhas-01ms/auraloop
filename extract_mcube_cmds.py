import os
import re
import shutil
import subprocess
import zipfile

AAR = os.path.join("AuraLoopBridge", "app", "libs", "mcube-sdk.aar")
if not os.path.isfile(AAR):
    raise SystemExit(f"Missing: {AAR}")

with zipfile.ZipFile(AAR, "r") as zf:
    jar_bytes = zf.read("classes.jar")

tmp_jar = "_mcube_classes.jar"
with open(tmp_jar, "wb") as f:
    f.write(jar_bytes)

with zipfile.ZipFile(tmp_jar, "r") as jf:
    classes = sorted(n for n in jf.namelist() if n.endswith(".class"))
    print(f"Total .class files in mcube-sdk.aar: {len(classes)}")
    for c in classes:
        print(" ", c)

    print("\n=== HEART-RATE / BLE COMMAND EXTRACTION ===")
    for cname in classes:
        raw = jf.read(cname)
        ascii_hits = sorted({
            m.group(0).decode("ascii", "ignore")
            for m in re.finditer(rb"[A-Za-z0-9_\-]{4,60}", raw)
            if any(k in m.group(0).lower() for k in (b"heart", b"hr", b"real", b"start", b"stop", b"cc0", b"fd0", b"ffe", b"measur", b"ppg", b"write", b"sync", b"sport", b"keep"))
        })

        # Extract hardcoded Java `new byte[]{...}` bytecode patterns: 0xBC 0x08 (newarray byte)
        arrays = []
        i = 0
        n = len(raw)
        while i < n - 3:
            if raw[i] == 0xBC and raw[i + 1] == 0x08:
                vals = {}
                j = i + 2
                limit = min(n - 2, i + 140)
                while j < limit:
                    if raw[j] == 0x59:  # dup
                        j += 1
                        # read index
                        op = raw[j]
                        if 0x03 <= op <= 0x08:
                            idx = op - 3; j += 1
                        elif op == 0x10 and j + 1 < n:
                            idx = raw[j + 1]; j += 2
                        else:
                            break
                        if j >= n:
                            break
                        # read byte value
                        op2 = raw[j]
                        if 0x02 <= op2 <= 0x08:
                            val = (op2 - 3) & 0xFF; j += 1
                        elif op2 == 0x10 and j + 1 < n:
                            val = raw[j + 1] & 0xFF; j += 2
                        elif op2 == 0x11 and j + 2 < n:
                            val = raw[j + 2] & 0xFF; j += 3
                        else:
                            break
                        if j < n and raw[j] == 0x54:  # bastore
                            vals[idx] = val
                            j += 1
                        else:
                            break
                    else:
                        break
                if len(vals) >= 2:
                    max_k = max(vals)
                    arr = [vals.get(k, 0) for k in range(max_k + 1)]
                    arrays.append(" ".join(f"{b:02X}" for b in arr))
                i = j
            else:
                i += 1

        if ascii_hits or arrays:
            print(f"\n[{cname}]")
            if ascii_hits:
                print("  Symbols:", ", ".join(ascii_hits[:24]))
            if arrays:
                for a in sorted(set(arrays)):
                    print(f"  byte[] = [ {a} ]")

javap = shutil.which("javap")
if javap:
    print(f"\njavap detected at: {javap}")
os.remove(tmp_jar)
