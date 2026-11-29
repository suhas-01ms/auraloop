"""
Standalone Windows BLE + Paired Bluetooth Device Scanner.
Run directly for a table, or with --json for Streamlit.
"""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
import sys
from typing import Dict, List

from bleak import BleakScanner

WATCH_HINTS = ("FIRE", "BOLTT", "FB", "BSW", "MSFP", "DAFIT", "POLAR", "GARMIN", "NOISE", "BOAT", "WATCH", "BAND", "HRM", "MI ", "AMAZFIT")


def _get_windows_paired_bt() -> List[Dict]:
    results = []
    try:
        ps_cmd = (
            "Get-PnpDevice -Class Bluetooth | "
            "Select-Object FriendlyName,InstanceId,Status | "
            "ConvertTo-Json -Compress"
        )
        raw = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            text=True,
            timeout=6,
            stderr=subprocess.DEVNULL,
        ).strip()
        if not raw:
            return []
        items = json.loads(raw)
        if isinstance(items, dict):
            items = [items]
        for it in items:
            iid = str(it.get("InstanceId") or "").upper()
            m = re.search(r"DEV_([0-9A-F]{12})", iid)
            if not m:
                continue
            h = m.group(1)
            mac = ":".join(h[i : i + 2] for i in range(0, 12, 2))
            name = str(it.get("FriendlyName") or "Paired Bluetooth Device").strip()
            results.append({"name": name, "mac": mac, "rssi": -110, "source": "WIN_PAIRED"})
    except Exception:
        pass
    return results


async def scan_all(timeout: float = 8.0) -> List[Dict]:
    seen: Dict[str, Dict] = {}

    found = await BleakScanner.discover(timeout=timeout, return_adv=True)
    for addr, (dev, adv) in found.items():
        mac = addr.upper()
        name = (dev.name or getattr(adv, "local_name", None) or "Unnamed BLE Device").strip()
        rssi = getattr(adv, "rssi", -999)
        seen[mac] = {
            "name": name,
            "mac": mac,
            "rssi": int(rssi) if rssi is not None else -999,
            "source": "LIVE_BLE",
        }

    for dev in _get_windows_paired_bt():
        mac = dev["mac"]
        if mac not in seen:
            seen[mac] = dev
        elif seen[mac]["name"] == "Unnamed BLE Device" and dev["name"]:
            seen[mac]["name"] = dev["name"]

    rows = list(seen.values())

    def _rank(d: Dict):
        up = d["name"].upper()
        is_watch = any(h in up for h in WATCH_HINTS)
        named = d["name"] != "Unnamed BLE Device"
        return (0 if is_watch else (1 if named else 2), -d["rssi"], d["name"])

    rows.sort(key=_rank)
    return rows


def main() -> None:
    as_json = "--json" in sys.argv
    rows = asyncio.run(scan_all(timeout=8.0))
    if as_json:
        print(json.dumps(rows))
        return
    print(f"Total Bluetooth devices found: {len(rows)}\n")
    print(f"{'#':<3} {'SRC':<10} {'RSSI':<6} {'MAC ADDRESS':<20} NAME")
    print("-" * 72)
    for i, r in enumerate(rows, 1):
        print(f"{i:<3} {r['source']:<10} {r['rssi']:<6} {r['mac']:<20} {r['name']}")


if __name__ == "__main__":
    main()
