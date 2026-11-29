import asyncio
from bleak import BleakScanner

async def main():
    print("Scanning ALL nearby BLE devices for 8 seconds...")
    found = await BleakScanner.discover(timeout=8.0, return_adv=True)
    rows = []
    for addr, (dev, adv) in found.items():
        name = (dev.name or adv.local_name or "Unnamed").strip()
        rssi = getattr(adv, "rssi", -999)
        uuids = ",".join(adv.service_uuids or [])
        rows.append((name, addr.upper(), rssi, uuids))

    rows.sort(key=lambda r: (0 if "MSFP" in r[0].upper() else 1, -r[2], r[0]))
    print(f"Total BLE devices discovered: {len(rows)}\n")
    print(f"{'#':<3} {'RSSI':<6} {'MAC ADDRESS':<20} {'NAME':<26} SERVICES")
    print("-" * 82)
    for i, (name, mac, rssi, uuids) in enumerate(rows, 1):
        print(f"{i:<3} {rssi:<6} {mac:<20} {name[:25]:<26} {uuids}")

asyncio.run(main())
