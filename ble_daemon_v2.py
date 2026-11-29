"""
AuraLoop v2.5 — Universal Smartwatch & Fitness Band BLE Telemetry Daemon
Supports:
- Standard BLE Heart Rate Service (0x2A37: Fire-Boltt, Polar, Garmin, Coospo, Watches)
- Fire-Boltt / DaFit / MoYoung (0xFEEA, 6E400003, 0xAB..0x31, 0xFE 0xEA, 2-byte HR)
- mCube MSFP1045 (0xCC04 0x20 byte[10], 0xFD02 0x10 byte[2])
Auto-subscribes to all notify channels, direct MAC reconnect, and atomic JSON writes.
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
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, Optional, Tuple

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [BLE-v2.5] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
LOG = logging.getLogger("auraloop.ble")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
LIVE_STATE_PATH = DATA_DIR / "live_band_state.json"

DEFAULT_NAME = "MSFP1045"
DEFAULT_MAC = "BA:03:9C:36:65:5B"
MAC_RE = re.compile(r"^([0-9A-F]{2}:){5}[0-9A-F]{2}$")

SKIP_NOTIFY = ("00002a05",)
WRITE_HINTS = ("cc06", "cc02", "fee9", "fee2", "ffe1", "6e400002")

CMD_DAFIT_CONT = bytearray([0xAB, 0x00, 0x04, 0xFF, 0x31, 0xFF, 0x01])
CMD_DAFIT_HR = bytearray([0xAB, 0x00, 0x04, 0xFF, 0x31, 0x0A, 0x01])
CMD_MOYOUNG_HR = bytearray([0xFE, 0xEA, 0x10, 0x05, 0x6B, 0x01])


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    for attempt in range(5):
        try:
            os.replace(tmp_path, path)
            return
        except PermissionError:
            if attempt == 4:
                return
            time.sleep(0.03 * (attempt + 1))


class UniversalHeartRateFilter:
    def __init__(self) -> None:
        self.valid_window: Deque[float] = deque(maxlen=5)
        self.quality_flags: Deque[int] = deque(maxlen=20)
        self.history: Deque[Dict[str, Any]] = deque(maxlen=180)
        self.last_valid_hr: Optional[float] = None
        self.last_packet_ts: Optional[float] = None
        self.seen_primary_hr: bool = False
        self.packet_count: int = 0
        self.rejected_count: int = 0

    def decode_gatt_hr(self, char_uuid: str, data: bytearray) -> Tuple[Optional[int], str]:
        if not data:
            return None, "EMPTY"
        uid = char_uuid.lower()
        b0 = data[0]

        # 1. Standard Bluetooth SIG Heart Rate Measurement (0x2A37) — highest accuracy
        if "2a37" in uid and len(data) >= 2:
            self.seen_primary_hr = True
            hr = int(data[1]) if (b0 & 0x01) == 0 else int.from_bytes(data[1:3], "little")
            return hr, "SIG_2A37"

        # 2. mCube MSFP1045 primary (CC04, 0x20 header, byte[10])
        if "cc04" in uid and b0 == 0x20 and len(data) >= 11:
            self.seen_primary_hr = True
            return int(data[10]), "CC04_0x20"

        # 3. DaFit / Fire-Boltt AB..31 live HR response
        if b0 == 0xAB and len(data) >= 7 and data[4] == 0x31:
            self.seen_primary_hr = True
            return int(data[6]), "DAFIT_AB31"

        # 4. MoYoung / Fire-Boltt FE EA live HR response
        if len(data) >= 6 and b0 == 0xFE and data[1] == 0xEA and data[4] in (0x6B, 0x6E):
            self.seen_primary_hr = True
            return int(data[5]), "MOYOUNG_FEEA"

        # 5. mCube FD02 (0x10 header, byte[2])
        if "fd02" in uid and b0 == 0x10 and len(data) >= 3 and not self.seen_primary_hr:
            return int(data[2]), "FD02_0x10"

        # 6. Generic 2-byte HR characteristic (used by several Fire-Boltt / OEM watches)
        if len(data) == 2 and (40 <= data[1] <= 200) and not self.seen_primary_hr:
            return int(data[1]), f"HR2B_{uid[4:8].upper()}"

        return None, f"OTHER_{uid[4:8].upper()}_0x{b0:02X}_L{len(data)}"

    def ingest(self, raw_hr: int, source_tag: str, packet_hex: str) -> Optional[Dict[str, Any]]:
        if raw_hr <= 0:
            return None

        now = time.time()
        self.packet_count += 1
        accepted = True
        reject_reason = "OK"

        if not (40 <= raw_hr <= 205):
            accepted = False
            reject_reason = "OUT_OF_RANGE"
        elif self.last_valid_hr is not None and self.last_packet_ts is not None:
            dt = max(now - self.last_packet_ts, 0.5)
            if dt <= 3.0 and (abs(raw_hr - self.last_valid_hr) / dt) > 25.0:
                accepted = False
                reject_reason = "SPIKE_GT_25_BPM_S"

        if accepted and len(self.valid_window) >= 5:
            med = float(np.median(self.valid_window))
            if med > 0 and abs(raw_hr - med) / med > 0.20:
                accepted = False
                reject_reason = "MALIK_ECTOPIC_20PCT"

        if accepted:
            self.valid_window.append(float(raw_hr))
            self.last_valid_hr = float(raw_hr)
            self.quality_flags.append(1)
        else:
            self.rejected_count += 1
            self.quality_flags.append(0)

        self.last_packet_ts = now
        # Direct 1-to-1 accurate reading (3-beat median removes 1-sample jitter without lag)
        display_hr = (
            round(float(np.median(list(self.valid_window)[-3:])), 1)
            if self.valid_window
            else float(np.clip(raw_hr, 40, 205))
        )
        sqi_pct = round(100.0 * (sum(self.quality_flags) / max(len(self.quality_flags), 1)), 1)

        sample = {
            "t": round(now, 3),
            "hr": display_hr,
            "raw_hr": int(raw_hr),
            "sqi": sqi_pct,
            "valid": accepted,
            "reason": reject_reason,
        }
        self.history.append(sample)
        return {
            "current_hr_bpm": display_hr,
            "hr_bpm": display_hr,
            "raw_hr_bpm": int(raw_hr),
            "sqi_pct": sqi_pct,
            "accepted": accepted,
            "reject_reason": reject_reason,
            "source_char": source_tag,
            "packet_hex": packet_hex,
            "packet_count": self.packet_count,
            "rejected_count": self.rejected_count,
            "timestamp": now,
            "history": list(self.history),
        }


class DaemonStateWriter:
    def __init__(self, device_name: str, mac_address: str, mode: str) -> None:
        self.device_name = device_name
        self.mac_address = mac_address
        self.mode = mode
        self.events: Deque[str] = deque(maxlen=24)
        self.latest_metrics: Dict[str, Any] = {}
        self.reconnect_count: int = 0

    def log_event(self, msg: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        self.events.append(f"[{stamp}] {msg}")
        LOG.info(msg)

    def flush(self, connected: bool, reconnecting: bool = False, metrics: Optional[Dict[str, Any]] = None) -> None:
        if metrics:
            self.latest_metrics = metrics
        now = time.time()
        payload = {
            "device_name": self.device_name,
            "mac_address": self.mac_address,
            "mode": self.mode,
            "connected": connected,
            "reconnecting": reconnecting,
            "reconnect_count": self.reconnect_count,
            "daemon_pid": os.getpid(),
            "heartbeat_ts": now,
            "current_hr_bpm": self.latest_metrics.get("current_hr_bpm"),
            "hr_bpm": self.latest_metrics.get("hr_bpm"),
            "raw_hr_bpm": self.latest_metrics.get("raw_hr_bpm"),
            "sqi_pct": self.latest_metrics.get("sqi_pct", 0.0),
            "accepted": self.latest_metrics.get("accepted", False),
            "reject_reason": self.latest_metrics.get("reject_reason", "WAITING"),
            "source_char": self.latest_metrics.get("source_char", "NONE"),
            "packet_hex": self.latest_metrics.get("packet_hex", ""),
            "packet_count": self.latest_metrics.get("packet_count", 0),
            "rejected_count": self.latest_metrics.get("rejected_count", 0),
            "timestamp": self.latest_metrics.get("timestamp", 0.0),
            "history": self.latest_metrics.get("history", []),
            "status_log": list(self.events),
        }
        atomic_write_json(LIVE_STATE_PATH, payload)


async def run_virtual_loop(stop_evt: asyncio.Event) -> None:
    filt = UniversalHeartRateFilter()
    writer = DaemonStateWriter("MSFP1045-VIRTUAL", DEFAULT_MAC, "VIRTUAL_MCUBE")
    writer.log_event("Virtual mCube 0x20 byte[10] stream online (1 Hz)")
    t0 = time.time()
    rng = random.Random(42)

    while not stop_evt.is_set():
        elapsed = time.time() - t0
        rsa = 2.4 * math.sin(2.0 * math.pi * 0.11 * elapsed)
        drift = 3.5 * math.sin(2.0 * math.pi * (elapsed / 90.0))
        hr_int = int(round(np.clip(76.5 + drift + rsa + rng.gauss(0.0, 0.6), 52, 118)))

        pkt = bytearray(14)
        pkt[0] = 0x20
        pkt[1] = 0x0A
        pkt[10] = hr_int
        raw_hr, tag = filt.decode_gatt_hr("0000cc04-0000-1000-8000-00805f9b34fb", pkt)
        if raw_hr is not None:
            metrics = filt.ingest(raw_hr, tag, pkt.hex(" ").upper())
            if metrics:
                writer.flush(connected=True, reconnecting=False, metrics=metrics)
        await asyncio.sleep(1.0)

    writer.log_event("Virtual daemon stopped cleanly")
    writer.flush(connected=False, reconnecting=False)


async def run_real_ble_loop(
    mac: str,
    name: str,
    keepalive_sec: float,
    stop_evt: asyncio.Event,
) -> None:
    from bleak import BleakClient, BleakScanner

    filt = UniversalHeartRateFilter()
    writer = DaemonStateWriter(name, mac, "REAL_BLE")

    while not stop_evt.is_set():
        writer.log_event(f"Scanning for {name} [{mac}]")
        writer.flush(connected=False, reconnecting=True)

        target_device: Any = None
        try:
            found = await BleakScanner.discover(timeout=4.0, return_adv=True)
            for addr, (dev, adv) in found.items():
                d_addr = addr.upper()
                d_name = (dev.name or getattr(adv, "local_name", None) or "").strip()
                if mac and d_addr == mac.upper():
                    target_device = dev
                    writer.device_name = d_name or name
                    writer.mac_address = d_addr
                    break
            if target_device is None and name and name != "Unnamed BLE Device":
                for addr, (dev, adv) in found.items():
                    d_name = (dev.name or getattr(adv, "local_name", None) or "").strip()
                    if name.upper() in d_name.upper():
                        target_device = dev
                        writer.device_name = d_name
                        writer.mac_address = addr.upper()
                        break
        except Exception as exc:
            writer.log_event(f"BLE scan notice: {type(exc).__name__}")

        # Direct MAC fallback for already-paired Windows watches (e.g. Fire-Boltt)
        if target_device is None and MAC_RE.match(mac.upper()):
            target_device = mac.upper()
            writer.log_event(f"Trying direct paired MAC link: {target_device}")

        if target_device is None:
            writer.flush(connected=False, reconnecting=True)
            await asyncio.sleep(1.5)
            continue

        disconnected_evt = asyncio.Event()
        logged_other: set[str] = set()

        def _on_disconnect(_client: Any) -> None:
            writer.reconnect_count += 1
            writer.log_event("Watch disconnected — fast reconnect armed")
            disconnected_evt.set()

        def _make_handler(char_uuid: str):
            def _handler(_sender: Any, data: bytearray) -> None:
                pkt_hex = bytes(data).hex(" ").upper()
                raw_hr, tag = filt.decode_gatt_hr(char_uuid, data)
                if raw_hr is None:
                    if tag not in logged_other:
                        logged_other.add(tag)
                        writer.log_event(f"RX {tag}: {pkt_hex[:36]}")
                        writer.flush(connected=True, reconnecting=False)
                    return
                metrics = filt.ingest(raw_hr, tag, pkt_hex)
                if metrics:
                    writer.log_event(f"HR={metrics['current_hr_bpm']} BPM (raw={raw_hr}, {tag}, #{metrics['packet_count']})")
                    writer.flush(connected=True, reconnecting=False, metrics=metrics)

            return _handler

        try:
            async with BleakClient(
                target_device,
                timeout=12.0,
                disconnected_callback=_on_disconnect,
            ) as client:
                writer.log_event(f"GATT linked: {writer.device_name} [{writer.mac_address}]")

                subscribed = []
                write_targets = []
                has_2a37 = False

                for svc in client.services:
                    for ch in svc.characteristics:
                        u = ch.uuid.lower()
                        props = set(ch.properties or [])
                        if ("notify" in props or "indicate" in props) and not any(s in u for s in SKIP_NOTIFY):
                            try:
                                await client.start_notify(u, _make_handler(u))
                                subscribed.append(u[4:8].upper())
                                if "2a37" in u:
                                    has_2a37 = True
                            except Exception:
                                continue
                        if any(h in u for h in WRITE_HINTS) and ("write" in props or "write-without-response" in props):
                            use_resp = "write-without-response" not in props
                            write_targets.append((u, use_resp))

                writer.log_event(f"Subscribed: {', '.join(subscribed) or 'NONE'}")

                async def _send_keepalive() -> None:
                    if has_2a37 and filt.seen_primary_hr:
                        return
                    for w_uuid, use_resp in write_targets:
                        cmds = (CMD_MOYOUNG_HR, CMD_DAFIT_HR) if any(k in w_uuid for k in ("fee", "6e40")) else (CMD_DAFIT_CONT, CMD_DAFIT_HR)
                        for cmd in cmds:
                            try:
                                await client.write_gatt_char(w_uuid, cmd, response=use_resp)
                            except Exception:
                                continue

                await _send_keepalive()
                writer.flush(connected=True, reconnecting=False)

                last_ka = time.time()
                while client.is_connected and not disconnected_evt.is_set() and not stop_evt.is_set():
                    now = time.time()
                    if now - last_ka >= keepalive_sec:
                        await _send_keepalive()
                        last_ka = now
                    writer.flush(connected=True, reconnecting=False)
                    await asyncio.sleep(1.0)

        except Exception as exc:
            writer.log_event(f"GATT link retry: {type(exc).__name__}")

        writer.flush(connected=False, reconnecting=True)
        if not stop_evt.is_set():
            await asyncio.sleep(1.5)


def main() -> None:
    parser = argparse.ArgumentParser(description="AuraLoop v2.5 Universal Watch BLE Daemon")
    parser.add_argument("--mac", default=DEFAULT_MAC)
    parser.add_argument("--name", default=DEFAULT_NAME)
    parser.add_argument("--keepalive", type=float, default=3.0)
    parser.add_argument("--virtual", action="store_true")
    args = parser.parse_args()

    stop_evt = asyncio.Event()

    def _sig_handler(*_a: Any) -> None:
        stop_evt.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _sig_handler)
        except Exception:
            pass

    if args.virtual:
        asyncio.run(run_virtual_loop(stop_evt))
    else:
        asyncio.run(run_real_ble_loop(args.mac.strip().upper(), args.name.strip() or DEFAULT_NAME, args.keepalive, stop_evt))


if __name__ == "__main__":
    main()
