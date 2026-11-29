from __future__ import annotations
import argparse, asyncio, json, os, sys, time
from bleak import BleakClient, BleakScanner

parser = argparse.ArgumentParser(description="AuraLoop Universal BLE Streamer")
parser.add_argument("--mac", default="BA:03:A4:2A:23:75")
parser.add_argument("--name", default="MSFP1045")
args, _ = parser.parse_known_args()

TARGET_MAC = args.mac.strip()
DEVICE_NAME = args.name.strip()

UUID_HR_MEASUREMENT = "00002a37-0000-1000-8000-00805f9b34fb"
CHAR_NOTIFY_CC04   = "0000cc04-0000-1000-8000-00805f9b34fb"
CHAR_NOTIFY_FD02   = "0000fd02-0000-1000-8000-00805f9b34fb"
CHAR_WRITE_CC06    = "0000cc06-0000-1000-8000-00805f9b34fb"
CHAR_WRITE_CC02    = "0000cc02-0000-1000-8000-00805f9b34fb"

STATE_DIR = "data"
STATE_FILE = os.path.join(STATE_DIR, "live_band_state.json")
os.makedirs(STATE_DIR, exist_ok=True)

latest_hr = 0.0
packet_count = 0
last_packet_time = 0.0

def commit_hr(hr_val: float, raw_hex: str = "") -> None:
    global latest_hr, packet_count, last_packet_time
    if not (35.0 <= hr_val <= 215.0):
        return
    latest_hr = float(hr_val)
    packet_count += 1
    last_packet_time = time.time()
    state = {
        "device_name": DEVICE_NAME,
        "mac_address": TARGET_MAC,
        "connected": True,
        "current_hr_bpm": latest_hr,
        "hr_bpm": latest_hr,
        "timestamp": last_packet_time,
        "packet_count": packet_count
    }
    try:
        tmp = STATE_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f)
        os.replace(tmp, STATE_FILE)
    except Exception:
        pass

def on_standard_hr(sender, data: bytearray):
    if len(data) >= 2:
        hr = float(int.from_bytes(data[1:3], "little") if (data[0] & 0x01) else data[1])
        commit_hr(hr, data.hex())

def on_mcube_packet(sender, data: bytearray):
    b = list(data)
    hr_val = None
    if len(b) >= 11 and b[0] == 0x20 and (35 <= b[10] <= 215):
        hr_val = float(b[10])
    elif len(b) >= 3 and b[0] == 0x10 and (35 <= b[2] <= 215):
        hr_val = float(b[2])
    elif len(b) == 2 and (40 <= b[1] <= 200):
        hr_val = float(b[1])
    if hr_val is not None:
        commit_hr(hr_val, data.hex())

async def run_universal_stream():
    device = await BleakScanner.find_device_by_address(TARGET_MAC, timeout=8.0) or TARGET_MAC
    async with BleakClient(device, timeout=12.0) as client:
        subscribed = False
        try:
            await client.start_notify(UUID_HR_MEASUREMENT, on_standard_hr)
            subscribed = True
        except Exception:
            pass
        for c_uuid in (CHAR_NOTIFY_CC04, CHAR_NOTIFY_FD02):
            try:
                await client.start_notify(c_uuid, on_mcube_packet)
                subscribed = True
            except Exception:
                pass
        if not subscribed:
            for s in client.services:
                for c in s.characteristics:
                    if "notify" in c.properties:
                        try:
                            await client.start_notify(c.uuid, on_mcube_packet)
                        except Exception:
                            pass

        continuous_cmd = bytearray([0xAB, 0x00, 0x04, 0xFF, 0x31, 0xFF, 0x01])
        async def keep_alive():
            for c_write in (CHAR_WRITE_CC06, CHAR_WRITE_CC02):
                try:
                    await client.write_gatt_char(c_write, continuous_cmd, response=False)
                except Exception:
                    pass

        await keep_alive()
        tick = 0
        while True:
            tick += 1
            await asyncio.sleep(1.0)
            if tick % 2 == 0:
                await keep_alive()

if __name__ == "__main__":
    asyncio.run(run_universal_stream())
