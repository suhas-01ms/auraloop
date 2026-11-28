"""
test_live_hr_decode.py — Connects to MSFP1045 and prints real-time HR from CC04 Byte 10.
"""
import asyncio
from bleak import BleakClient

TARGET_MAC = "BA:03:A4:2A:23:75"
CHAR_NOTIFY_CC04 = "0000cc04-0000-1000-8000-00805f9b34fb"
CHAR_WRITE_CC06 = "0000cc06-0000-1000-8000-00805f9b34fb"

async def stream_live_hr():
    print(f"Connecting to MSFP1045 [{TARGET_MAC}]...")
    async with BleakClient(TARGET_MAC, timeout=12.0) as client:
        print("Connected to MSFP1045!")

        def on_packet(sender, data: bytearray):
            b = list(data)
            # mCube 0x20 frame: Byte 0 is 32 (0x20), Byte 10 is Heart Rate
            if len(b) >= 11 and b[0] == 0x20:
                hr_val = b[10]
                if 35 <= hr_val <= 210:
                    print(f"  >>> LIVE WRISTBAND HEART RATE: {hr_val} BPM <<<")

        await client.start_notify(CHAR_NOTIFY_CC04, on_packet)
        print("Subscribed to live channel CC04!")

        # Send start continuous measurement command to CC06
        cmd = bytearray([0xAB, 0x00, 0x04, 0xFF, 0x31, 0x0A, 0x01])
        await client.write_gatt_char(CHAR_WRITE_CC06, cmd, response=False)
        print(f"Sent HR start command to CC06 ({cmd.hex()}).")

        print("\nStreaming live HR from wrist for 20 seconds. Check your wristband screen...")
        for i in range(20):
            await asyncio.sleep(1.0)

if __name__ == "__main__":
    asyncio.run(stream_live_hr())
