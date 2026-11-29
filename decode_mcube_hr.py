import os
import struct
import zipfile

AAR = os.path.join("AuraLoopBridge", "app", "libs", "mcube-sdk.aar")

def parse_class(raw: bytes):
    pos = 8
    cp_count = struct.unpack_from(">H", raw, pos)[0]; pos += 2
    cp = [None] * cp_count
    i = 1
    while i < cp_count:
        tag = raw[pos]; pos += 1
        if tag == 1:
            ln = struct.unpack_from(">H", raw, pos)[0]; pos += 2
            cp[i] = ("Utf8", raw[pos:pos+ln].decode("utf-8", "replace")); pos += ln
        elif tag in (3, 4):
            val = struct.unpack_from(">i" if tag == 3 else ">f", raw, pos)[0]; pos += 4
            cp[i] = ("Int" if tag == 3 else "Float", val)
        elif tag in (5, 6):
            val = struct.unpack_from(">q" if tag == 5 else ">d", raw, pos)[0]; pos += 8
            cp[i] = ("Long" if tag == 5 else "Double", val)
            i += 1
        elif tag in (7, 8, 16, 19, 20):
            idx = struct.unpack_from(">H", raw, pos)[0]; pos += 2
            cp[i] = (f"Tag{tag}", idx)
        elif tag in (9, 10, 11, 12, 17, 18):
            a, b = struct.unpack_from(">HH", raw, pos); pos += 4
            cp[i] = (f"Ref{tag}", a, b)
        elif tag == 15:
            pos += 3
            cp[i] = ("MH",)
        else:
            raise ValueError(f"Unknown CP tag {tag}")
        i += 1

    def resolve(idx):
        if not (1 <= idx < cp_count) or cp[idx] is None:
            return f"#{idx}"
        entry = cp[idx]
        t = entry[0]
        if t in ("Utf8", "Int", "Float", "Long", "Double"):
            return str(entry[1])
        if t in ("Tag7", "Tag8"):
            return resolve(entry[1])
        if t == "Ref12":
            return f"{resolve(entry[1])}:{resolve(entry[2])}"
        if t in ("Ref9", "Ref10", "Ref11"):
            return f"{resolve(entry[1])}.{resolve(entry[2])}"
        return str(entry)

    pos += 6  # access, this, super
    if_cnt = struct.unpack_from(">H", raw, pos)[0]; pos += 2 + 2 * if_cnt

    fields = []
    f_cnt = struct.unpack_from(">H", raw, pos)[0]; pos += 2
    for _ in range(f_cnt):
        acc, name_i, desc_i, ac = struct.unpack_from(">HHHH", raw, pos); pos += 8
        cval = None
        for _ in range(ac):
            an, al = struct.unpack_from(">HI", raw, pos); pos += 6
            if resolve(an) == "ConstantValue" and al == 2:
                cval = resolve(struct.unpack_from(">H", raw, pos)[0])
            pos += al
        fields.append((resolve(name_i), resolve(desc_i), cval))

    methods = []
    m_cnt = struct.unpack_from(">H", raw, pos)[0]; pos += 2
    for _ in range(m_cnt):
        acc, name_i, desc_i, ac = struct.unpack_from(">HHHH", raw, pos); pos += 8
        code = b""
        for _ in range(ac):
            an, al = struct.unpack_from(">HI", raw, pos); pos += 6
            if resolve(an) == "Code":
                code_len = struct.unpack_from(">I", raw, pos + 4)[0]
                code = raw[pos + 8:pos + 8 + code_len]
            pos += al
        methods.append((resolve(name_i), resolve(desc_i), code))

    return cp, resolve, fields, methods

def disasm_brief(code: bytes, resolve):
    # Clean JVM instruction printer focused on constants, byte arrays, field/method calls
    out = []
    pc = 0
    n = len(code)
    TWO_BYTE = {16, 21, 22, 23, 24, 25, 54, 55, 56, 57, 58, 169, 188}
    THREE_BYTE = {17, 19, 20, 132, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 178, 179, 180, 181, 182, 183, 184, 187, 189, 192, 193, 198, 199}
    FIVE_BYTE = {185, 186, 200, 201}
    while pc < n:
        op = code[pc]
        if op == 18 and pc + 1 < n:  # ldc
            out.append(f"  {pc:3d}: ldc {resolve(code[pc+1])}"); pc += 2
        elif op in (19, 20) and pc + 2 < n:
            out.append(f"  {pc:3d}: ldc_w {resolve(struct.unpack_from('>H', code, pc+1)[0])}"); pc += 3
        elif op == 16 and pc + 1 < n:  # bipush
            v = struct.unpack_from(">b", code, pc+1)[0]
            out.append(f"  {pc:3d}: bipush {v} (0x{v & 0xFF:02X})"); pc += 2
        elif op == 17 and pc + 2 < n:  # sipush
            v = struct.unpack_from(">h", code, pc+1)[0]
            out.append(f"  {pc:3d}: sipush {v} (0x{v & 0xFFFF:04X})"); pc += 3
        elif 2 <= op <= 8:
            out.append(f"  {pc:3d}: iconst_{op-3}"); pc += 1
        elif op == 188 and pc + 1 < n:
            out.append(f"  {pc:3d}: newarray type={code[pc+1]}"); pc += 2
        elif op == 84:
            out.append(f"  {pc:3d}: bastore"); pc += 1
        elif op == 51:
            out.append(f"  {pc:3d}: baload"); pc += 1
        elif op in (178, 179, 180, 181, 182, 183, 184) and pc + 2 < n:
            names = {178:"getstatic",179:"putstatic",180:"getfield",181:"putfield",182:"invokevirtual",183:"invokespecial",184:"invokestatic"}
            ref = resolve(struct.unpack_from(">H", code, pc+1)[0])
            out.append(f"  {pc:3d}: {names[op]} {ref}"); pc += 3
        elif op == 170:  # tableswitch
            pad = (4 - ((pc + 1) % 4)) % 4
            p = pc + 1 + pad
            _, lo, hi = struct.unpack_from(">iii", code, p)
            pc = p + 12 + 4 * (hi - lo + 1)
        elif op == 171:  # lookupswitch
            pad = (4 - ((pc + 1) % 4)) % 4
            p = pc + 1 + pad
            _, npairs = struct.unpack_from(">ii", code, p)
            pc = p + 8 + 8 * npairs
        elif op == 196:  # wide
            pc += 6 if code[pc+1] == 132 else 4
        elif op == 197:
            pc += 4
        elif op in TWO_BYTE:
            pc += 2
        elif op in THREE_BYTE:
            pc += 3
        elif op in FIVE_BYTE:
            pc += 5
        else:
            pc += 1
    return "\n".join(out)

with zipfile.ZipFile(AAR, "r") as zf:
    jar_data = zf.read("classes.jar")
with open("_tmp_sdk.jar", "wb") as f:
    f.write(jar_data)

with zipfile.ZipFile("_tmp_sdk.jar", "r") as jf:
    print("=== 1. UUID CONSTANTS (com/mcube/ms/sdk/a/b.class) ===")
    _, res, fields, methods = parse_class(jf.read("com/mcube/ms/sdk/a/b.class"))
    for fn, fd, fv in fields:
        print(f"  {fn} ({fd}) = {fv}")
    for mn, md, mc in methods:
        if mn == "<clinit>":
            print(disasm_brief(mc, res))

    print("\n=== 2. MSDefinition CONSTANTS ===")
    _, res, fields, methods = parse_class(jf.read("com/mcube/ms/sdk/definitions/MSDefinition.class"))
    for fn, fd, fv in fields:
        if any(k in fn.upper() for k in ("HEART", "HR", "OXYGEN", "ECG", "BP", "TEST", "REAL")):
            print(f"  {fn} ({fd}) = {fv}")

    print("\n=== 3. UserModule.setHeartRateTest & HR Methods ===")
    _, res, fields, methods = parse_class(jf.read("com/mcube/ms/sdk/modules/UserModule.class"))
    for mn, md, mc in methods:
        if any(k in mn.lower() for k in ("heart", "hr", "test", "real", "display")):
            print(f"\nMethod {mn}{md}:")
            print(disasm_brief(mc, res))

    print("\n=== 4. BLE Engine (com/mcube/ms/sdk/a/a.class) Realtime & Notify Methods ===")
    _, res, fields, methods = parse_class(jf.read("com/mcube/ms/sdk/a/a.class"))
    for mn, md, mc in methods:
        if any(k in mn.lower() for k in ("real", "heart", "sync", "write", "notif", "conn")):
            print(f"\nMethod {mn}{md}:")
            print(disasm_brief(mc, res)[:1500])

os.remove("_tmp_sdk.jar")
