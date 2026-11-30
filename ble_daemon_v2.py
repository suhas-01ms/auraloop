"""
AuraLoop — Dedicated Fire-Boltt 039 BLE, LSL (pylsl), and Virtual 1 Hz Daemon
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import random
import signal
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, Optional, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s [DAEMON] %(levelname)s %(message)s", datefmt="%H:%M:%S")
LOG = logging.getLogger("auraloop.daemon")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
LIVE_STATE_PATH = DATA_DIR / "live_band_state.json"

TARGET_NAME = "FireBoltt 039"
TARGET_MAC = "F7:83:34:70:01:32"

CMD_DAFIT_CONT = bytearray([0xAB, 0x00, 0x04, 0xFF, 0x31, 0xFF, 0x01])
CMD_DAFIT_HR = bytearray([0xAB, 0x00, 0x04, 0xFF, 0x31, 0x0A, 0x01])
CMD_MOYOUNG_HR = bytearray([0xFE, 0xEA, 0x10, 0x05, 0x6B, 0x01])


def atomic_write(path: Path, payload: Dict[str, Any]) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    for attempt in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.015 * (attempt + 1))


class FireBolttFilter:
    def __init__(self) -> None:
        self.history: Deque[Dict[str, Any]] = deque(maxlen=240)
        self.last_valid_hr: Optional[float] = None
        self.packet_count = 0
        self.rejected_count = 0

    def decode(self, char_uuid: str, data: bytearray) -> Tuple[Optional[int], str]:
        if not data:
            return None, "EMPTY"
        u = char_uuid.lower()
        b0 = data[0]

        if "2a37" in u and len(data) >= 2:
            hr = int(data[1]) if (b0 & 0x01) == 0 else int.from_bytes(data[1:3], "little")
            if 35 <= hr <= 220:
                return hr, "SIG_2A37"

        if b0 == 0xAB and len(data) >= 7 and data[4] == 0x31:
            hr = int(data[6])
            if 35 <= hr <= 220:
                return hr, "DAFIT_AB31"

        if len(data) >= 6 and b0 == 0xFE and data[1] == 0xEA:
            hr = int(data[5])
            if 35 <= hr <= 220:
                return hr, "MOYOUNG_FEEA"

        if b0 == 0x20 and len(data) >= 11:
            hr = int(data[10])
            if 35 <= hr <= 220:
                return hr, "MCUBE_0x20"

        if len(data) == 2 and (35 <= data[1] <= 220):
            return int(data[1]), f"HR2B_{u[4:8].upper()}"

        return None, f"OTHER_{u[4:8].upper()}"

    def ingest(self, raw_hr: int, tag: str) -> Dict[str, Any]:
        now = time.time()
        if self.last_valid_hr is not None and abs(raw_hr - self.last_valid_hr) > 35:
            self.rejected_count += 1
            return {
                "current_hr_bpm": float(self.last_valid_hr),
                "raw_hr_bpm": int(raw_hr),
                "sqi_pct": 85.0,
                "source_char": tag,
                "packet_count": self.packet_count,
                "timestamp": now,
            }
        self.packet_count += 1
        self.last_valid_hr = float(raw_hr)
        self.history.append({"t": round(now, 3), "hr": float(raw_hr), "raw_hr": int(raw_hr), "valid": True})
        return {
            "current_hr_bpm": float(raw_hr),
            "raw_hr_bpm": int(raw_hr),
            "sqi_pct": 100.0,
            "source_char": tag,
            "packet_count": self.packet_count,
            "timestamp": now,
        }


class FireBolttWriter:
    def __init__(self, name: str, mac: str, filt: FireBolttFilter, mode: str = "REAL_BLE") -> None:
        self.name = name
        self.mac = mac
        self.filt = filt
        self.mode = mode
        self.events: Deque[str] = deque(maxlen=24)
        self.latest_hr: Optional[float] = None
        self.latest_tag = "NONE"

    def log(self, msg: str) -> None:
        self.events.append(f"[{time.strftime('%H:%M:%S')}] {msg}")
        LOG.info(msg)

    def flush(self, connected: bool, reconnecting: bool = False, metrics: Optional[Dict[str, Any]] = None) -> None:
        now = time.time()
        if metrics:
            self.latest_hr = metrics.get("current_hr_bpm")
            self.latest_tag = metrics.get("source_char", "NONE")

        payload = {
            "device_name": self.name,
            "mac_address": self.mac,
            "mode": self.mode,
            "connected": connected,
            "reconnecting": reconnecting,
            "daemon_pid": os.getpid(),
            "heartbeat_ts": now,
            "current_hr_bpm": self.latest_hr,
            "raw_hr_bpm": int(self.latest_hr) if self.latest_hr else None,
            "sqi_pct": 100.0 if self.filt.packet_count > 0 else 0.0,
            "source_char": self.latest_tag,
            "packet_count": self.filt.packet_count,
            "rejected_count": self.filt.rejected_count,
            "timestamp": now,
            "history": list(self.filt.history),
            "status_log": list(self.events),
        }
        atomic_write(LIVE_STATE_PATH, payload)


async def run_virtual_daemon(stop_evt: asyncio.Event) -> None:
    filt = FireBolttFilter()
    writer = FireBolttWriter("MSFP1045-VIRTUAL", "00:11:22:MC:UB:E0", filt, mode="VIRTUAL_MCUBE")
    writer.log("Started Virtual mCube 0x20 1 Hz Stream.")
    t0 = time.time()
    rng = random.Random(2026)
    while not stop_evt.is_set():
        elapsed = time.time() - t0
        if elapsed < 15.0:
            base = 73.0 + 1.5 * math.sin(elapsed * 0.5)
        elif elapsed < 45.0:
            base = 84.0 + 2.0 * math.sin(elapsed * 0.7)
        else:
            base = max(71.0, 84.0 - (elapsed - 45.0) * 0.32) + 1.2 * math.sin(elapsed * 0.4)
        hr = int(round(base + rng.uniform(-0.8, 0.8)))
        m = filt.ingest(hr, "VIRTUAL_0x20")
        writer.log(f"VIRTUAL BEAT #{m['packet_count']}: {hr} BPM [0x20]")
        writer.flush(connected=True, reconnecting=False, metrics=m)
        await asyncio.sleep(1.0)


async def run_lsl_daemon(stop_evt: asyncio.Event) -> None:
    filt = FireBolttFilter()
    writer = FireBolttWriter("LSL-PPG-STREAM", "LSL://LOCAL", filt, mode="LSL_STREAM")
    try:
        from pylsl import StreamInlet, resolve_streams
        writer.log("Resolving Lab Streaming Layer (LSL) PPG/HR streams...")
        writer.flush(connected=False, reconnecting=True)
        streams = resolve_streams(wait_time=3.0)
        if not streams:
            writer.log("No active LSL outlet found; falling back to virtual LSL simulation.")
            await run_virtual_daemon(stop_evt)
            return
        inlet = StreamInlet(streams[0])
        writer.log(f"Attached to LSL stream: {streams[0].name()}")
        while not stop_evt.is_set():
            sample, _ = inlet.pull_sample(timeout=1.0)
            if sample:
                hr = int(round(max(35.0, min(210.0, float(sample[0])))))
                m = filt.ingest(hr, "PYLSL_INLET")
                writer.flush(connected=True, reconnecting=False, metrics=m)
            await asyncio.sleep(0.1)
    except Exception as exc:
        writer.log(f"pylsl fallback ({type(exc).__name__}): switching to virtual stream.")
        await run_virtual_daemon(stop_evt)


async def run_fireboltt_daemon(mac: str, name: str, stop_evt: asyncio.Event) -> None:
    from bleak import BleakClient, BleakScanner

    filt = FireBolttFilter()
    writer = FireBolttWriter(name, mac, filt, mode="REAL_BLE")

    while not stop_evt.is_set():
        writer.log(f"Connecting directly to {name} [{mac}]...")
        writer.flush(connected=False, reconnecting=True)

        target = None
        try:
            found = await BleakScanner.discover(timeout=4.0, return_adv=True, scanning_mode="active")
            for addr, (dev, adv) in found.items():
                if addr.upper() == mac.upper():
                    target = dev
                    writer.name = (dev.name or getattr(adv, "local_name", None) or name).strip()
                    break
        except Exception:
            pass

        if target is None:
            target = mac.upper()

        disc_evt = asyncio.Event()

        def _on_disc(_c: Any) -> None:
            writer.log("Watch disconnected — auto-reconnecting...")
            disc_evt.set()

        def _make_cb(char_uuid: str):
            def _cb(_s: Any, data: bytearray) -> None:
                raw_hr, tag = filt.decode(char_uuid, data)
                if raw_hr is not None:
                    m = filt.ingest(raw_hr, tag)
                    writer.log(f"LIVE BEAT #{m['packet_count']}: {raw_hr} BPM [{tag}]")
                    writer.flush(connected=True, reconnecting=False, metrics=m)

            return _cb

        try:
            async with BleakClient(target, timeout=12.0, disconnected_callback=_on_disc) as client:
                writer.log(f"Connected to {writer.name} [{writer.mac}]")

                writes = []
                for svc in client.services:
                    for ch in svc.characteristics:
                        u = ch.uuid.lower()
                        props = set(ch.properties or [])
                        if "notify" in props or "indicate" in props:
                            try:
                                await client.start_notify(ch, _make_cb(u))
                            except Exception:
                                pass
                        if any(k in u for k in ("fee", "6e40", "ffe", "2a37")) and ("write" in props or "write-without-response" in props):
                            writes.append((ch, "write-without-response" not in props))

                async def _send_wake() -> None:
                    for ch_obj, use_resp in writes:
                        for trg in (CMD_DAFIT_HR, CMD_DAFIT_CONT, CMD_MOYOUNG_HR):
                            try:
                                await client.write_gatt_char(ch_obj, trg, response=use_resp)
                            except Exception:
                                pass

                await _send_wake()
                writer.flush(connected=True, reconnecting=False)

                last_w = time.time()
                while client.is_connected and not disc_evt.is_set() and not stop_evt.is_set():
                    now = time.time()
                    if now - last_w >= 2.5:
                        await _send_wake()
                        last_w = now
                    writer.flush(connected=True, reconnecting=False)
                    await asyncio.sleep(0.5)
        except Exception as exc:
            writer.log(f"Connection retry: {type(exc).__name__}")

        writer.flush(connected=False, reconnecting=True)
        if not stop_evt.is_set():
            await asyncio.sleep(1.2)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mac", default=TARGET_MAC)
    p.add_argument("--name", default=TARGET_NAME)
    p.add_argument("--virtual", action="store_true")
    p.add_argument("--lsl", action="store_true")
    p.add_argument("--keepalive", default="3")
    args, _ = p.parse_known_args()

    stop_evt = asyncio.Event()

    def _stop(*_a: Any) -> None:
        stop_evt.set()

    for s in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(s, _stop)
        except Exception:
            pass

    if args.virtual:
        asyncio.run(run_virtual_daemon(stop_evt))
    elif args.lsl:
        asyncio.run(run_lsl_daemon(stop_evt))
    else:
        asyncio.run(run_fireboltt_daemon(args.mac.strip().upper(), args.name.strip() or TARGET_NAME, stop_evt))


if __name__ == "__main__":
    main()
