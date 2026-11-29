import os, zipfile
from decode_mcube_hr import parse_class, disasm_brief

AAR = os.path.join("AuraLoopBridge", "app", "libs", "mcube-sdk.aar")
with zipfile.ZipFile(AAR, "r") as zf:
    jar_data = zf.read("classes.jar")
with open("_tmp2.jar", "wb") as f:
    f.write(jar_data)

with zipfile.ZipFile("_tmp2.jar", "r") as jf:
    print("=== UserModule: setHeartRateTest / setHeartRate* ===")
    _, res, _, methods = parse_class(jf.read("com/mcube/ms/sdk/modules/UserModule.class"))
    for mn, md, mc in methods:
        if "heart" in mn.lower() or "rate" in mn.lower():
            print(f"\nMethod {mn}{md}:")
            print(disasm_brief(mc, res))

    print("\n=== BLE a/a.class: setRealtimeNotification & onCharacteristicChanged ===")
    _, res, _, methods = parse_class(jf.read("com/mcube/ms/sdk/a/a.class"))
    for mn, md, mc in methods:
        if mn in ("setRealtimeNotification", "onCharacteristicChanged") or "heart" in mn.lower():
            txt = disasm_brief(mc, res)
            print(f"\nMethod {mn}{md}:")
            if mn == "onCharacteristicChanged":
                lines = txt.splitlines()
                for idx, ln in enumerate(lines):
                    if "HeartRate" in ln or "aS:" in ln or "bb:" in ln:
                        start = max(0, idx - 14)
                        end = min(len(lines), idx + 12)
                        print(f"  --- around line {idx} ---")
                        print("\n".join(lines[start:end]))
            else:
                print(txt)

os.remove("_tmp2.jar")
