"""
phase1_connect_live_msfp.py
Connects to MSFP1045 using mCube CC00 service and triggers live heart rate stream.
"""
import asyncio, os, zipfile
from bleak import BleakClient, BleakScanner

AAR_PATH = os.path.join("AuraLoopBridge", "app", "libs", "mcube-sdk.aar")

# Extracted mCube GATT UUIDs
SERVICE_CC00 = "0000cc00-0000-1000-8000-00805f9b34fb"
CHAR_WRITE_CC01 = "0000cc01-0000-1000-8000-00805f9b34fb"
CHAR_NOTIFY_CC02 = "0000cc02-0000-1000-8000-00805f9b34fb"

# Inspect MSDefinition constants from AAR
def get_aar_constants():
    print("--- Inspecting mCube SDK Constants ---")
    if not os.path.isfile(AAR_PATH):
        return
    with zipfile.ZipFile(AAR_PATH, "r") as zf:
        if "classes.jar" in zf.namelist():
            with open("_temp.jar", "wb") as f:
                f.write(zf.read("classes.jar"))
            with zipfile.ZipFile("_temp.jar", "r") as jf:
                for name in jf.namelist():
                    if "MSDefinition" in name or "b/a" in name:
                        content = jf.read(name)
                        print(f"Loaded {name} ({len(content)} bytes)")
            if os.path.exists("_temp.jar"):
                os.remove("_temp.jar")

async def scan_and_stream():
    print("\nScanning for MSFP1045 (15 seconds)... KEEP THE WRISTBAND SCREEN LIT!")
    target = None

    def detection_callback(device, advertisement_data):
        nonlocal target
        dname = (device.name or advertisement_data.local_name or "").upper()
        if "MSFP" in dname or device.address.upper().startswith("BA:03:A4"):
            target = device
            print(f"\n>>> FOUND TARGET: {device.name} [{device.address}] (RSSI: {advertisement_data.rssi} dBm)")

    scanner = BleakScanner(detection_callback)
    await scanner.start()
    for sec in range(15):
        if target:
            break
        print(f"  Searching... {15 - sec}s remaining", end="\r")
        await asyncio.sleep(1.0)
    await scanner.stop()

    if not target:
        print("\nCould not find MSFP1045. Please check:")
        print("  1. Is phone Bluetooth OFF?")
        print("  2. Did you tap the wristband screen so it lights up?")
        return

    print(f"\nConnecting to {target.name} [{target.address}]...")
    async with BleakClient(target, timeout=15.0) as client:
        print("CONNECTED TO WRISTBAND!")
        
        def on_data_received(sender, data: bytearray):
            raw_bytes = list(data)
            hex_str = data.hex()
            # Parse heart rate candidates from the packet
            print(f"[LIVE MSFP PACKET] Hex: {hex_str} | Bytes: {raw_bytes}")
            for b in raw_bytes:
                if 45 <= b <= 180:
                    print(f"   >>> HR Candidate Value: {b} BPM <<<")

        # Subscribe to mCube CC02 Notification Channel
        try:
            await client.start_notify(CHAR_NOTIFY_CC02, on_data_received)
            print(f"Subscribed to mCube notification stream on CC02 ({CHAR_NOTIFY_CC02})")
        except Exception as e:
            print(f"CC02 subscribe notice: {e}")

        # Try standard 2A37 Heart Rate as well
        for s in client.services:
            for c in s.characteristics:
                if "2a37" in c.uuid.lower() and "notify" in c.properties:
                    try:
                        await client.start_notify(c.uuid, on_data_received)
                        print("Subscribed to standard 0x2A37 HR characteristic")
                    except Exception:
                        pass

        # Send mCube start heart rate test command packets to CC01
        # mCube command frame structure: [Header 0xAB, Length, CommandType, SubCmd, Params...]
        commands = [
            bytearray([0xAB, 0x00, 0x04, 0xFF, 0x31, 0x0A, 0x01]), # Standard mCube HR Start
            bytearray([0xAB, 0x00, 0x03, 0xFF, 0x31, 0x01]),       # Alternative HR Start trigger
            bytearray([0xAB, 0x00, 0x04, 0xFF, 0x32, 0x80, 0x01]), # Continuous measurement enable
        ]
        
        for cmd in commands:
            try:
                await client.write_gatt_char(CHAR_WRITE_CC01, cmd, response=False)
                print(f"Sent command to CC01: {cmd.hex()}")
                await asyncio.sleep(1.0)
            except Exception as e:
                print(f"Write notice for {cmd.hex()}: {e}")

        print("\nStreaming live packets for 20 seconds. Switch the band to the HR screen or wear it on your wrist...")
        for i in range(20):
            await asyncio.sleep(1.0)
            print(f"Streaming... {20 - i}s remaining", end="\r")

if __name__ == "__main__":
    get_aar_constants()
    asyncio.run(scan_and_stream())
