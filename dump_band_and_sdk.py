"""
dump_band_and_sdk.py
1. Disassembles mcube-sdk.aar bytecode to find the exact byte index for Heart Rate.
2. Connects to MSFP1045 [BA:03:A4:2A:23:75] and reads all real GATT services & characteristics.
3. Subscribes to all active notification channels and streams live packets.
"""
import asyncio, os, zipfile
from bleak import BleakClient, BleakScanner

TARGET_MAC = "BA:03:A4:2A:23:75"
AAR_PATH = os.path.join("AuraLoopBridge", "app", "libs", "mcube-sdk.aar")

def analyze_sdk_jar():
    print("=== 1. ANALYZING mcube-sdk.aar BYTECODE ===")
    if not os.path.isfile(AAR_PATH):
        print(f"AAR not found at {AAR_PATH}")
        return
    with zipfile.ZipFile(AAR_PATH, "r") as zf:
        if "classes.jar" in zf.namelist():
            with open("_temp.jar", "wb") as f:
                f.write(zf.read("classes.jar"))
            with zipfile.ZipFile("_temp.jar", "r") as jf:
                for name in jf.namelist():
                    if name.endswith(".class") and any(k in name for k in ("a/a", "a/b", "b/a", "BLEModule", "MSDefinition")):
                        data = jf.read(name)
                        # Check references to onHeartRateChanged
                        if b"onHeartRateChanged" in data:
                            print(f"  [+] Found onHeartRateChanged handler in: {name}")
                        # Print all UUID-like hex sequences
                        for part in data.split(b"\x00"):
                            if len(part) in (16, 36) and b"-" in part:
                                try:
                                    print(f"      UUID ref in {name}: {part.decode('ascii')}")
                                except Exception:
                                    pass
            if os.path.exists("_temp.jar"):
                os.remove("_temp.jar")

async def live_band_stream():
    print(f"\n=== 2. CONNECTING DIRECTLY TO MSFP1045 [{TARGET_MAC}] ===")
    
    # Scan with fallback
    device = await BleakScanner.find_device_by_address(TARGET_MAC, timeout=10.0)
    if not device:
        print(f"Target {TARGET_MAC} not seen in 10s scan, connecting directly...")
        device = TARGET_MAC

    async with BleakClient(device, timeout=15.0) as client:
        print(f"CONNECTED TO {TARGET_MAC}!\n")
        print("=== 3. REAL GATT TABLE ON MSFP1045 ===")
        
        notify_chars = []
        write_chars = []

        for svc in client.services:
            print(f"\n[SERVICE] {svc.uuid} ({svc.description})")
            for ch in svc.characteristics:
                props = ",".join(ch.properties)
                print(f"   [CHAR] {ch.uuid} | Properties: [{props}] | Handle: {ch.handle}")
                if "notify" in ch.properties or "indicate" in ch.properties:
                    notify_chars.append(ch.uuid)
                if "write" in ch.properties or "write-without-response" in ch.properties:
                    write_chars.append(ch.uuid)

        print(f"\nFound {len(notify_chars)} Notification Channels and {len(write_chars)} Write Channels.")

        # Real-time packet callback
        def on_packet_received(sender, data: bytearray):
            b_list = list(data)
            hex_repr = data.hex()
            print(f"\n>>> [LIVE PACKET from {sender}]")
            print(f"    Hex: {hex_repr}")
            print(f"    Bytes (decimal): {b_list}")
            # Highlight any byte that matches realistic Heart Rate range (40 - 180 BPM)
            hr_matches = [(idx, val) for idx, val in enumerate(b_list) if 45 <= val <= 180]
            if hr_matches:
                print(f"    *** Heart Rate Candidates *** -> {hr_matches}")

        # Subscribe to all available notification channels
        print("\n=== 4. SUBSCRIBING TO LIVE DATA CHANNELS ===")
        for ch_uuid in notify_chars:
            try:
                await client.start_notify(ch_uuid, on_packet_received)
                print(f"  [SUCCESS] Subscribed to {ch_uuid}")
            except Exception as e:
                print(f"  [FAILED] Could not subscribe to {ch_uuid}: {e}")

        # Try sending general heart rate start commands to write channels
        start_payloads = [
            bytearray([0xAB, 0x00, 0x04, 0xFF, 0x31, 0x0A, 0x01]),
            bytearray([0xAB, 0x00, 0x03, 0xFF, 0x31, 0x01]),
            bytearray([0x01, 0x00]),
            bytearray([0x18, 0x01]),
        ]
        for w_uuid in write_chars:
            for payload in start_payloads:
                try:
                    await client.write_gatt_char(w_uuid, payload, response=False)
                    print(f"  Sent trigger {payload.hex()} to write char {w_uuid}")
                    await asyncio.sleep(0.3)
                except Exception:
                    pass

        print("\n" + "="*60)
        print("LISTENING FOR LIVE BIOMETRICS FOR 25 SECONDS...")
        print(">>> Look at your wristband screen right now! If the green LED underneath is on,")
        print(">>> stay still or navigate to the Heart Rate screen on the band.")
        print("="*60 + "\n")

        for i in range(25):
            await asyncio.sleep(1.0)
            print(f"Listening... {25 - i}s left", end="\r")

if __name__ == "__main__":
    analyze_sdk_jar()
    asyncio.run(live_band_stream())
