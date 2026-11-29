import asyncio
import sys
import time
from bleak import BleakClient

CMD_CONTINUOUS = bytearray([0xAB, 0x00, 0x04, 0xFF, 0x31, 0xFF, 0x01])
CMD_HR_ONCE    = bytearray([0xAB, 0x00, 0x04, 0xFF, 0x31, 0x0A, 0x01])
CHAR_CC04 = "0000cc04-0000-1000-8000-00805f9b34fb"
CHAR_FD02 = "0000fd02-0000-1000-8000-00805f9b34fb"
CHAR_CC06 = "0000cc06-0000-1000-8000-00805f9b34fb"
CHAR_CC02 = "0000cc02-0000-1000-8000-00805f9b34fb"
CHAR_FD01 = "0000fd01-0000-1000-8000-00805f9b34fb"
CHAR_FFE1 = "0000ffe1-0000-1000-8000-00805f9b34fb"

async def main():
    mac = sys.argv[1].upper()
    print(f"Connecting to {mac} ...")
    async with BleakClient(mac, timeout=15.0) as client:
        print(f"Connected: {client.is_connected}")

        def make_cb(tag):
            def cb(_sender, data: bytearray):
                ts = time.strftime("%H:%M:%S")
                hx = bytes(data).hex(" ").upper()
                hr = None
                if tag == "CC04" and len(data) >= 11 and data[0] == 0x20:
                    hr = int(data[10])
                elif tag == "FD02" and len(data) >= 3 and data[0] == 0x10:
                    hr = int(data[2])
                print(f"[{ts}] RX {tag:<4} len={len(data):<2} HR={hr} hex={hx}")
            return cb

        for uuid, tag in [(CHAR_CC04, "CC04"), (CHAR_FD02, "FD02"), ("0000cc03-0000-1000-8000-00805f9b34fb", "CC03"), ("0000cc05-0000-1000-8000-00805f9b34fb", "CC05"), ("0000ffe2-0000-1000-8000-00805f9b34fb", "FFE2")]:
            try:
                await client.start_notify(uuid, make_cb(tag))
                print(f"Subscribed: {tag}")
            except Exception as e:
                print(f"Skip {tag}: {e}")

        for sec in range(16):
            if sec % 2 == 0:
                for w_uuid in (CHAR_CC06, CHAR_CC02, CHAR_FD01, CHAR_FFE1):
                    for cmd in (CMD_CONTINUOUS, CMD_HR_ONCE):
                        try:
                            await client.write_gatt_char(w_uuid, cmd, response=False)
                        except Exception:
                            pass
            await asyncio.sleep(1.0)

asyncio.run(main())
