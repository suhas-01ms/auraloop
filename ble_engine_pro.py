"""
AuraLoop Pro — Clean Standalone Bluetooth Scanner & Multi-Watch BLE Telemetry Engine
Modes:
  python ble_engine_pro.py --scan
  python ble_engine_pro.py --mac <MAC> --name <NAME>
  python ble_engine_pro.py --virtual
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import random
import re
import signal
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [BLE-PRO] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
LOG = logging.getLogger("auraloop.pro.ble")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

STATE_PATH = DATA_DIR / "pro_live_state.json"
SESSION_CTRL_PATH = DATA_DIR / "pro_session_ctrl.json"

MAC_RE = re.compile(r"^([0-9A-F]{2}:){5}[0-9A-F]{2}$")
WATCH_HINTS = (
    "FIRE", "BOLTT", "FB", "BSW", "MSFP", "DAFIT", "POLAR",
    "GARMIN", "NOISE", "BOAT", "WATCH", "BAND", "HRM", "AMAZFIT", "MI ",
)
SKIP_NOTIFY = ("00002a05",)
WRITE_HINTS = ("cc06", "cc02", "cc05", "fee9", "fee2", "ffe1", "6e400002")

# Factory mCube UserModule.setHeartRateTest(true) + Fire-Boltt / DaFit / MoYoung triggers
CMD_MCUBE_HR_ON = bytearray([0x06, 0x01])
CMD_DAFIT_CONT = bytearray([0xAB, 0x00, 0x04, 0xFF, 0x31, 0xFF, 0x01])
CMD_DAFIT_HR = bytearray([0xAB, 0x00, 0x04, 0xFF, 0x31, 0x0A, 0x01])
CMD_MOYOUNG_HR = bytearray([0xFE, 0xEA, 0x10, 0x05, 0x6B, 0x01])


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    for attempt in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 4:
                return
            time.sleep(0.025 * (attempt + 1))


def _windows_paired_bluetooth() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    try:
        ps = (
            "Get-PnpDevice -Class Bluetooth | "
            "Select-Object FriendlyName,InstanceId,Status | "
            "ConvertTo-Json -Compress"
        )
        raw = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", ps],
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
            raw12 = m.group(1)
            mac = ":".join(raw12[i : i + 2] for i in range(0, 12, 2))
            fname = str(it.get("FriendlyName") or "Paired BT Device").strip()
            rows.append({"name": fname, "mac": mac, "rssi": -110, "source": "PAIRED"})
    except Exception:
        pass
    return rows


async def scan_all_devices(timeout: float = 8.0) -> List[Dict[str, Any]]:
    from bleak import BleakScanner

    seen: Dict[str, Dict[str, Any]] = {}
    found = await BleakScanner.discover(timeout=timeout, return_adv=True)
    for addr, (dev, adv) in found.items():
        mac = addr.upper()
        name = (dev.name or getattr(adv, "local_name", None) or "Unnamed BLE Device").strip()
        rssi = getattr(adv, "rssi", -999)
        seen[mac] = {
            "name": name,
            "mac": mac,
            "rssi": int(rssi) if rssi is not None else -999,
            "source": "LIVE",
        }

    for dev in _windows_paired_bluetooth():
        mac = dev["mac"]
        if mac not in seen:
            seen[mac] = dev
        elif seen[mac]["name"] == "Unnamed BLE Device" and dev["name"]:
            seen[mac]["name"] = dev["name"]

    out = list(seen.values())

    def _sort_key(d: Dict[str, Any]):
        up = d["name"].upper()
        is_watch = any(h in up for h in WATCH_HINTS)
        is_named = d["name"] != "Unnamed BLE Device"
        return (0 if is_watch else (1 if is_named else 2), -d["rssi"], d["name"])

    out.sort(key=_sort_key)
    return out


class HeartRateDecoderFilter:
    def __init__(self) -> None:
        self.valid_window: Deque[float] = deque(maxlen=5)
        self.quality_flags: Deque[int] = deque(maxlen=20)
        self.history: Deque[Dict[str, Any]] = deque(maxlen=180)
        self.last_valid_hr: Optional[float] = None
        self.last_packet_ts: Optional[float] = None
        self.seen_primary: bool = False
        self.packet_count: int = 0
        self.rejected_count: int = 0

    def decode(self, char_uuid: str, data: bytearray) -> Tuple[Optional[int], str]:
        if not data:
            return None, "EMPTY"
        uid = char_uuid.lower()
        b0 = data[0]

        # 1. Standard Bluetooth SIG Heart Rate Measurement (0x2A37: Fire-Boltt / Polar / Garmin)
        if "2a37" in uid and len(data) >= 2:
            self.seen_primary = True
            hr = int(data[1]) if (b0 & 0x01) == 0 else int.from_bytes(data[1:3], "little")
            return hr, "SIG_2A37"

        # 2. mCube MSFP1045 Real-Time HR Packet (CC04, 0x20 header, byte[10])
        if "cc04" in uid and b0 == 0x20 and len(data) >= 11:
            self.seen_primary = True
            return int(data[10]), "CC04_0x20"

        # 3. DaFit / Fire-Boltt AB..31 live HR notification
        if b0 == 0xAB and len(data) >= 7 and data[4] == 0x31:
            self.seen_primary = True
            return int(data[6]), "DAFIT_AB31"

        # 4. MoYoung / Fire-Boltt FE EA live HR notification
        if len(data) >= 6 and b0 == 0xFE and data[1] == 0xEA and data[4] in (0x6B, 0x6E):
            self.seen_primary = True
            return int(data[5]), "MOYOUNG_FEEA"

        # 5. Block known MSFP1045 static device-status frame on FD02 (10 01 4B ... 60 00 00)
        if "fd02" in uid and b0 == 0x10:
            if len(data) == 10 and data[1] == 0x01 and data[7] == 0x60 and data[8] == 0x00:
                return None, "FD02_STATUS_BLOCKED"
            if len(data) >= 3 and not self.seen_primary:
                return int(data[2]), "FD02_0x10"

        # 6. 2-byte live HR characteristic fallback
        if len(data) == 2 and (42 <= data[1] <= 195) and not self.seen_primary:
            return int(data[1]), f"HR2B_{uid[4:8].upper()}"

        return None, f"RAW_{uid[4:8].upper()}_0x{b0:02X}_L{len(data)}"

    def ingest(self, raw_hr: int, source_tag: str, pkt_hex: str) -> Optional[Dict[str, Any]]:
        if raw_hr <= 0:
            return None

        now = time.time()
        self.packet_count += 1
        accepted = True
        reason = "OK"

        if not (40 <= raw_hr <= 205):
            accepted = False
            reason = "OUT_OF_RANGE"
        elif self.last_valid_hr is not None and self.last_packet_ts is not None:
            dt = max(now - self.last_packet_ts, 0.5)
            if dt <= 3.0 and (abs(raw_hr - self.last_valid_hr) / dt) > 25.0:
                accepted = False
                reason = "SPIKE_GT_25_BPM_S"

        if accepted and len(self.valid_window) >= 5:
            med5 = float(np.median(self.valid_window))
            if med5 > 0 and abs(raw_hr - med5) / med5 > 0.20:
                accepted = False
                reason = "MALIK_ECTOPIC"

        if accepted:
            self.valid_window.append(float(raw_hr))
            self.last_valid_hr = float(raw_hr)
            self.quality_flags.append(1)
        else:
            self.rejected_count += 1
            self.quality_flags.append(0)

        self.last_packet_ts = now
        display_hr = (
            round(float(np.median(list(self.valid_window)[-3:])), 1)
            if self.valid_window
            else float(np.clip(raw_hr, 40, 205))
        )
        sqi_pct = round(100.0 * (sum(self.quality_flags) / max(len(self.quality_flags), 1)), 1)

        self.history.append(
            {
                "t": round(now, 3),
                "hr": display_hr,
                "raw_hr": int(raw_hr),
                "sqi": sqi_pct,
                "valid": accepted,
                "reason": reason,
            }
        )
        return {
            "current_hr_bpm": display_hr,
            "hr_bpm": display_hr,
            "raw_hr_bpm": int(raw_hr),
            "sqi_pct": sqi_pct,
            "accepted": accepted,
            "reject_reason": reason,
            "source_char": source_tag,
            "packet_hex": pkt_hex,
            "packet_count": self.packet_count,
            "rejected_count": self.rejected_count,
            "timestamp": now,
            "history": list(self.history),
        }


class StatePublisher:
    def __init__(self, device_name: str, mac: str, mode: str) -> None:
        self.device_name = device_name
        self.mac = mac
        self.mode = mode
        self.events: Deque[str] = deque(maxlen=24)
        self.latest: Dict[str, Any] = {}
        self.reconnect_count = 0

    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        self.events.append(line)
        LOG.info(msg)

    def flush(self, connected: bool, reconnecting: bool = False, metrics: Optional[Dict[str, Any]] = None) -> None:
        if metrics:
            self.latest = metrics
        now = time.time()
        payload = {
            "device_name": self.device_name,
            "mac_address": self.mac,
            "mode": self.mode,
            "connected": connected,
            "reconnecting": reconnecting,
            "reconnect_count": self.reconnect_count,
            "daemon_pid": os.getpid(),
            "heartbeat_ts": now,
            "current_hr_bpm": self.latest.get("current_hr_bpm"),
            "hr_bpm": self.latest.get("hr_bpm"),
            "raw_hr_bpm": self.latest.get("raw_hr_bpm"),
            "sqi_pct": self.latest.get("sqi_pct", 0.0),
            "accepted": self.latest.get("accepted", False),
            "reject_reason": self.latest.get("reject_reason", "WAITING"),
            "source_char": self.latest.get("source_char", "NONE"),
            "packet_hex": self.latest.get("packet_hex", ""),
            "packet_count": self.latest.get("packet_count", 0),
            "rejected_count": self.latest.get("rejected_count", 0),
            "timestamp": self.latest.get("timestamp", 0.0),
            "history": self.latest.get("history", []),
            "status_log": list(self.events),
        }
        atomic_write_json(STATE_PATH, payload)


def _read_session_ctrl() -> Dict[str, Any]:
    if not SESSION_CTRL_PATH.exists():
        return {"session_active": False, "session_start_ts": 0.0, "stress": 7}
    try:
        return json.loads(SESSION_CTRL_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {"session_active": False, "session_start_ts": 0.0, "stress": 7}


async def run_virtual(stop_evt: asyncio.Event) -> None:
    """
    Physiologically responsive Virtual mCube (0x20 byte[10]) stream:
    - Calibrates cleanly around ~74 BPM resting baseline for first 14s
    - Elevates realistically with subjective stress rating
    - Exhibits genuine ~11s latency + smooth vagal deceleration (-7 to -9 BPM) during active 60s protocols
    """
    filt = HeartRateDecoderFilter()
    pub = StatePublisher("MSFP1045-VIRTUAL", "BA:03:A4:2A:23:75", "VIRTUAL_MCUBE")
    pub.log("Virtual mCube 0x20 byte[10] physiological engine online (1 Hz)")
    t0 = time.time()
    rng = random.Random(2026)

    while not stop_evt.is_set():
        now = time.time()
        elapsed = now - t0
        ctrl = _read_session_ctrl()
        stress = int(ctrl.get("stress", 7))
        active = bool(ctrl.get("session_active", False))
        s_start = float(ctrl.get("session_start_ts", 0.0) or 0.0)

        # Clean resting calibration during first 15s, then reflect tonic stress
        if elapsed < 15.0:
            target_hr = 74.0
        else:
            tonic_shift = max(-4.0, (stress - 4.0) * 2.4)
            target_hr = 74.0 + tonic_shift
            if active and s_start > 0:
                s_dt = max(0.0, now - s_start)
                # Realistic 8-12s autonomic latency before vagal braking engages
                if s_dt > 8.0:
                    drop = 8.5 * (1.0 - math.exp(-(s_dt - 8.0) / 16.0))
                    target_hr -= drop

        # Respiratory sinus arrhythmia (0.1 Hz during paced breathing, 0.22 Hz at rest)
        resp_hz = 0.10 if active else 0.22
        rsa = (2.6 if active else 1.4) * math.sin(2.0 * math.pi * resp_hz * elapsed)
        hr_int = int(round(np.clip(target_hr + rsa + rng.gauss(0.0, 0.55), 52, 125)))

        pkt = bytearray(14)
        pkt[0] = 0x20
        pkt[1] = 0x0A
        pkt[10] = hr_int
        raw_hr, tag = filt.decode("0000cc04-0000-1000-8000-00805f9b34fb", pkt)
        if raw_hr is not None:
            metrics = filt.ingest(raw_hr, tag, pkt.hex(" ").upper())
            if metrics:
                pub.flush(connected=True, reconnecting=False, metrics=metrics)
        await asyncio.sleep(1.0)

    pub.log("Virtual engine stopped")
    pub.flush(connected=False, reconnecting=False)


async def run_real_ble(mac: str, name: str, stop_evt: asyncio.Event) -> None:
    from bleak import BleakClient, BleakScanner

    filt = HeartRateDecoderFilter()
    pub = StatePublisher(name, mac, "REAL_BLE")

    while not stop_evt.is_set():
        pub.log(f"Linking BLE: {name} [{mac}]")
        pub.flush(connected=False, reconnecting=True)

        target: Any = None
        try:
            found = await BleakScanner.discover(timeout=4.5, return_adv=True)
            for addr, (dev, adv) in found.items():
                if addr.upper() == mac.upper():
                    target = dev
                    pub.device_name = (dev.name or getattr(adv, "local_name", None) or name).strip()
                    pub.mac = addr.upper()
                    break
        except Exception as exc:
            pub.log(f"Scan warning: {type(exc).__name__}")

        if target is None and MAC_RE.match(mac.upper()):
            target = mac.upper()
            pub.log(f"Direct connecting to paired MAC {target}")

        if target is None:
            pub.flush(connected=False, reconnecting=True)
            await asyncio.sleep(1.5)
            continue

        disc_evt = asyncio.Event()
        seen_other: set[str] = set()

        def _on_disc(_client: Any) -> None:
            pub.reconnect_count += 1
            pub.log("Peripheral disconnected — auto-reconnect armed")
            disc_evt.set()

        def _make_cb(char_uuid: str):
            def _cb(_sender: Any, data: bytearray) -> None:
                hx = bytes(data).hex(" ").upper()
                raw_hr, tag = filt.decode(char_uuid, data)
                if raw_hr is None:
                    if tag not in seen_other:
                        seen_other.add(tag)
                        pub.log(f"Ignored non-HR frame {tag}: {hx[:34]}")
                        pub.flush(connected=True, reconnecting=False)
                    return
                metrics = filt.ingest(raw_hr, tag, hx)
                if metrics:
                    pub.log(f"LIVE HR={metrics['current_hr_bpm']} BPM (raw={raw_hr}, {tag}, #{metrics['packet_count']})")
                    pub.flush(connected=True, reconnecting=False, metrics=metrics)

            return _cb

        try:
            async with BleakClient(target, timeout=12.0, disconnected_callback=_on_disc) as client:
                pub.log(f"GATT connected: {pub.device_name} [{pub.mac}]")

                sub_list = []
                writes = []
                has_2a37 = False

                for svc in client.services:
                    for ch in svc.characteristics:
                        u = ch.uuid.lower()
                        props = set(ch.properties or [])
                        if ("notify" in props or "indicate" in props) and not any(s in u for s in SKIP_NOTIFY):
                            try:
                                await client.start_notify(u, _make_cb(u))
                                sub_list.append(u[4:8].upper())
                                if "2a37" in u:
                                    has_2a37 = True
                            except Exception:
                                continue
                        if any(h in u for h in WRITE_HINTS) and ("write" in props or "write-without-response" in props):
                            use_resp = "write-without-response" not in props
                            writes.append((u, use_resp))

                pub.log(f"Subscribed channels: {', '.join(sub_list) or 'NONE'}")

                async def _kick_hr() -> None:
                    if has_2a37 and filt.seen_primary:
                        return
                    for w_uuid, use_resp in writes:
                        if "cc06" in w_uuid or "cc02" in w_uuid:
                            cmds = (CMD_MCUBE_HR_ON, CMD_DAFIT_CONT, CMD_DAFIT_HR)
                        elif "fee" in w_uuid or "6e40" in w_uuid:
                            cmds = (CMD_MOYOUNG_HR, CMD_DAFIT_HR)
                        else:
                            cmds = (CMD_DAFIT_HR,)
                        for cmd in cmds:
                            try:
                                await client.write_gatt_char(w_uuid, cmd, response=use_resp)
                            except Exception:
                                continue

                await _kick_hr()
                pub.flush(connected=True, reconnecting=False)

                last_kick = time.time()
                while client.is_connected and not disc_evt.is_set() and not stop_evt.is_set():
                    now = time.time()
                    pkt_age = now - (filt.last_packet_ts or 0.0)
                    if (now - last_kick >= 4.0) and pkt_age >= 3.0:
                        await _kick_hr()
                        last_kick = now
                    pub.flush(connected=True, reconnecting=False)
                    await asyncio.sleep(1.0)
        except Exception as exc:
            pub.log(f"Link retry pending ({type(exc).__name__})")

        pub.flush(connected=False, reconnecting=True)
        if not stop_evt.is_set():
            await asyncio.sleep(1.5)


def main() -> None:
    parser = argparse.ArgumentParser(description="AuraLoop Pro BLE Engine")
    parser.add_argument("--scan", action="store_true")
    parser.add_argument("--virtual", action="store_true")
    parser.add_argument("--mac", default="BA:03:9C:36:65:5B")
    parser.add_argument("--name", default="MSFP1045")
    args = parser.parse_args()

    if args.scan:
        rows = asyncio.run(scan_all_devices(timeout=8.0))
        print(json.dumps(rows))
        return

    stop_evt = asyncio.Event()

    def _stop(*_a: Any) -> None:
        stop_evt.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _stop)
        except Exception:
            pass

    if args.virtual:
        asyncio.run(run_virtual(stop_evt))
    else:
        asyncio.run(run_real_ble(args.mac.strip().upper(), args.name.strip() or "BLE Watch", stop_evt))


if __name__ == "__main__":
    main()
