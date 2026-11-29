import asyncio
import sys
import time
from bleak import BleakClient

TRIGGER = bytearray([0xAB, 0x00, 0x04, 0xFF, 0x31, 0x0A, 0x01])

async def main():
    if len(sys.argv) < 2:
        print("Usage: python probe_msfp.py <MAC_ADDRESS>")
        return
    mac = sys.argv[1].upper()
    print(f"Connecting to {mac} ...")

    async with BleakClient(mac, timeout=15.0) as client:
        print(f"Connected: {client.is_connected}")
        notify_chars = []
        write_chars = []

        for svc in client.services:
            for ch in svc.characteristics:
                props = set(ch.properties or [])
                u = ch.uuid.lower()
                print(f"  CHAR {ch.handle:<4} {u}  props={sorted(props)}")
                if "notify" in props or "indicate" in props:
                    notify_chars.append(u)
                if ("cc06" in u or "cc02" in u) and ("write" in props or "write-without-response" in props):
                    write_chars.append((u, "write-without-response" not in props))

        def make_cb(u):
            def cb(_sender, data: bytearray):
                ts = time.strftime("%H:%M:%S")
                hx = bytes(data).hex(" ").upper()
                hr = None
                if "cc04" in u and len(data) >= 11 and data[0] == 0x20:
                    hr = int(data[10])
                elif "fd02" in u and len(data) >= 3 and data[0] == 0x10:
                    hr = int(data[2])
                print(f"[{ts}] RX {u[4:8].upper()} len={len(data):<2} HR={hr} hex={hx}")
            return cb

        for u in notify_chars:
            try:
                await client.start_notify(u, make_cb(u))
                print(f"Subscribed: {u[4:8].upper()}")
            except Exception as e:
                print(f"Subscribe skipped {u[4:8].upper()}: {e}")

        for sec in range(20):
            if sec % 5 == 0:
                for u, use_resp in write_chars:
                    try:
                        await client.write_gatt_char(u, TRIGGER, response=use_resp)
                        print(f"[{time.strftime('%H:%M:%S')}] TX trigger -> {u[4:8].upper()} (resp={use_resp})")
                    except Exception as e:
                        print(f"TX err {u[4:8].upper()}: {e}")
            await asyncio.sleep(1.0)

asyncio.run(main())
