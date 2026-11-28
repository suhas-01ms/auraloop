"""
phase1_inspect_msfp1045.py
1. Extracts exact GATT UUIDs & command constants from AuraLoopBridge/app/libs/mcube-sdk.aar
2. Connects to MSFP1045 [BA:03:A4:2A:23:75] (or any nearby MSFP band) via Windows BLE (bleak)
   and prints all GATT Services, Characteristics, and live notification bytes.
"""
import asyncio, os, re, zipfile
from bleak import BleakClient, BleakScanner

AAR_PATH = os.path.join("AuraLoopBridge", "app", "libs", "mcube-sdk.aar")
TARGET_MAC = "BA:03:A4:2A:23:75"

def inspect_aar_uuids() -> None:
    print("=== 1. EXTRACTING GATT UUIDS & CONSTANTS FROM mcube-sdk.aar ===")
    if not os.path.isfile(AAR_PATH):
        print(f"AAR not found at {AAR_PATH}")
        return
    uuid_pattern = re.compile(rb"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
    ascii_pattern = re.compile(rb"[ -~]{4,60}")
    with zipfile.ZipFile(AAR_PATH, "r") as zf:
        if "classes.jar" in zf.namelist():
            jar_bytes = zf.read("classes.jar")
            with open("_temp_classes.jar", "wb") as f:
                f.write(jar_bytes)
            with zipfile.ZipFile("_temp_classes.jar", "r") as jf:
                for name in jf.namelist():
                    if name.endswith(".class"):
                        data = jf.read(name)
                        uuids = [u.decode("ascii") for u in uuid_pattern.findall(data)]
                        if uuids:
                            print(f"  Class {name} -> UUIDs: {uuids}")
                        if any(k in name for k in ("a/a", "b/a", "c/b")):
                            strings = [s.decode("ascii", errors="ignore") for s in ascii_pattern.findall(data)]
                            interesting = [
                                s for s in strings
                                if any(w in s.lower() for w in ("uuid", "0000", "hr", "heart", "ble", "gatt", "notify", "write", "msfp", "band"))
                            ]
                            if interesting:
                                print(f"  Class {name} strings: {interesting[:25]}")
            os.remove("_temp_classes.jar")

async def inspect_live_band() -> None:
    print("\n=== 2. CONNECTING TO LIVE MSFP1045 WRISTBAND OVER WINDOWS BLE ===")
    devices = await BleakScanner.discover(timeout=4.0)
    target_addr = None
    for d in devices:
        name = d.name or ""
        if d.address.upper() == TARGET_MAC or "MSFP" in name.upper():
            target_addr = d.address
            print(f"  Found Target Band: {name} [{d.address}]")
            break
    if not target_addr:
        print(f"  Direct scan did not see {TARGET_MAC}; trying direct connection to {TARGET_MAC}...")
        target_addr = TARGET_MAC

    try:
        async with BleakClient(target_addr, timeout=12.0) as client:
            print(f"  CONNECTED to {target_addr}!")
            for svc in client.services:
                print(f"  [SERVICE] {svc.uuid} ({svc.description})")
                for char in svc.characteristics:
                    props = ",".join(char.properties)
                    print(f"     [CHAR] {char.uuid} | props={props} | handle={char.handle}")
                    if "read" in char.properties:
                        try:
                            val = await client.read_gatt_char(char.uuid)
                            print(f"        READ value: hex={val.hex()} | ints={list(val)} | str={val.decode('utf-8', errors='ignore')}")
                        except Exception as e:
                            print(f"        READ err: {e}")

            def make_cb(c_uuid: str):
                def _cb(_sender, data: bytearray):
                    print(f"  [NOTIFY from {c_uuid}] hex={data.hex()} | uint8={list(data)}")
                return _cb

            for svc in client.services:
                for char in svc.characteristics:
                    if "notify" in char.properties or "indicate" in char.properties:
                        try:
                            await client.start_notify(char.uuid, make_cb(char.uuid))
                            print(f"  Subscribed to notifications on {char.uuid}")
                        except Exception as e:
                            print(f"  Could not subscribe {char.uuid}: {e}")

            print("\n  Listening for 10 seconds of live packets from MSFP1045 (trigger HR on your band now!)...")
            await asyncio.sleep(10.0)
    except Exception as e:
        print(f"  BLE connection error: {e}")

if __name__ == "__main__":
    inspect_aar_uuids()
    asyncio.run(inspect_live_band())
