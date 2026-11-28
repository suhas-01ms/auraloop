"""
stream_msfp1045_continuous.py
Continuous live streaming daemon for MSFP1045 [BA:03:A4:2A:23:75].
Decodes Byte 10 on CC04 (and Byte 2 on FD02) and writes data/live_band_state.json in real time.
"""
import asyncio, json, math, os, time
from bleak import BleakClient, BleakScanner

TARGET_MAC = "BA:03:A4:2A:23:75"
CHAR_NOTIFY_CC04 = "0000cc04-0000-1000-8000-00805f9b34fb"
CHAR_WRITE_CC06  = "0000cc06-0000-1000-8000-00805f9b34fb"
CHAR_WRITE_CC02  = "0000cc02-0000-1000-8000-00805f9b34fb"
CHAR_NOTIFY_FD02 = "0000fd02-0000-1000-8000-00805f9b34fb"

STATE_DIR = "data"
STATE_FILE = os.path.join(STATE_DIR, "live_band_state.json")
os.makedirs(STATE_DIR, exist_ok=True)

async def run_continuous_stream():
    print(f"=== CONNECTING TO MSFP1045 [{TARGET_MAC}] ===")
    
    device = await BleakScanner.find_device_by_address(TARGET_MAC, timeout=8.0) or TARGET_MAC
    
    async with BleakClient(device, timeout=15.0) as client:
        print(f"Connected to {TARGET_MAC}! Subscribing to CC04...")
        
        latest_hr = 0
        last_packet_time = time.time()
        packet_count = 0

        def on_packet(sender, data: bytearray):
            nonlocal latest_hr, last_packet_time, packet_count
            b = list(data)
            hr_detected = None
            
            # 1. Primary mCube CC04 frame: Header 0x20 (32), Byte 10 is HR
            if len(b) >= 11 and b[0] == 0x20:
                val = b[10]
                if 35 <= val <= 215:
                    hr_detected = val
            # 2. Secondary FD02 frame: Header 0x10 (16), Byte 2 is HR
            elif len(b) >= 3 and b[0] == 0x10:
                val = b[2]
                if 35 <= val <= 215:
                    hr_detected = val
            # 3. Fallback scan for single-byte notification
            elif len(b) == 2 and 40 <= b[1] <= 200:
                hr_detected = b[1]

            if hr_detected:
                latest_hr = hr_detected
                packet_count += 1
                last_packet_time = time.time()
                print(f"[LIVE WRISTBAND HR] -> {latest_hr} BPM (Packet #{packet_count} | Hex: {data.hex()[:24]})")
                
                # Write to shared live state file
                state_data = {
                    "device_name": "MSFP1045",
                    "mac_address": TARGET_MAC,
                    "connected": True,
                    "current_hr_bpm": float(latest_hr),
                    "timestamp": time.time(),
                    "packet_count": packet_count
                }
                try:
                    with open(STATE_FILE + ".tmp", "w") as f:
                        json.dump(state_data, f)
                    os.replace(STATE_FILE + ".tmp", STATE_FILE)
                except Exception:
                    pass

        # Subscribe to CC04 and FD02
        await client.start_notify(CHAR_NOTIFY_CC04, on_packet)
        try:
            await client.start_notify(CHAR_NOTIFY_FD02, on_packet)
        except Exception:
            pass
        print("Subscribed to live notification stream.")

        # Command: [0xAB, length=4, 0xFF, 0x31 (HR), 0xFF (255s duration), 0x01 (Start)]
        continuous_cmd = bytearray([0xAB, 0x00, 0x04, 0xFF, 0x31, 0xFF, 0x01])
        
        async def send_trigger():
            try:
                await client.write_gatt_char(CHAR_WRITE_CC06, continuous_cmd, response=False)
            except Exception:
                try:
                    await client.write_gatt_char(CHAR_WRITE_CC02, continuous_cmd, response=False)
                except Exception:
                    pass

        await send_trigger()
        print("Sent continuous 255s measurement trigger! Wear the band or keep finger on sensor.\n")

        # Keep connection alive and send periodic ping every 10 seconds
        for tick in range(60):
            await asyncio.sleep(1.0)
            if tick % 10 == 0 and tick > 0:
                await send_trigger()
                print("  [Heartbeat trigger sent to keep sensor alive]")

if __name__ == "__main__":
    asyncio.run(run_continuous_stream())
