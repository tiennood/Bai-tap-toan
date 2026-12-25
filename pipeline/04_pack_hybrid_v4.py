import struct

def read_othe(path):
    with open(path, 'rb') as f:
        magic, ver, nb, nph = struct.unpack('<4sBBB', f.read(7))
        assert magic == b'OTHE'
        boards = []
        for _ in range(nb):
            blk, me, np_ = struct.unpack('<QBB', f.read(10))
            pats = []
            stride = 0
            for _ in range(np_):
                if ver == 4:
                    plen, ns = struct.unpack('<BB', f.read(2))
                else:
                    plen = 8
                    ns, = struct.unpack('<B', f.read(1))
                sq = f.read(ns * plen)
                pats.append((plen, ns, sq))
                stride += 59049 if plen == 10 else 6561
            phases = []
            for _ in range(nph):
                sc = f.read(14)
                w = f.read(2 * stride)
                phases.append((sc, w))
            boards.append({'blk': blk, 'me': me, 'np': np_, 'pats': pats, 'stride': stride, 'phases': phases, 'nph': nph})
    return ver, nph, boards

ver4, nph4, b4 = read_othe('models/eval_20xu_v4.bin')
ver3, nph3, b3 = read_othe('models/eval_20xu_v3.bin')
assert ver4 == 4 and nph4 == 12 and ver3 == 3 and nph3 == 6

# Verify exact phase mapping identity for Octagon-12 (max_emp=48):
# ph12 = clamp(11 - (emp*12)//49, 0, 11); ph6 = clamp(5 - (emp*6)//49, 0, 5)
# Note: check whether ph12 // 2 == ph6 for every emp in 0..48!
mismatches = 0
for emp in range(49):
    p6 = max(0, min(5, 5 - (emp * 6) // 49))
    p12 = max(0, min(11, 11 - (emp * 12) // 49))
    if p12 // 2 != p6:
        mismatches += 1
        print(f"emp={emp}: p6={p6}, p12={p12}, p12//2={p12//2}")
print(f"Octagon-12 phase mapping check (0..48): mismatches={mismatches}")

# Duplicate each of v3's 6 phases -> 12 phases cleanly (exact bit-for-bit identical evaluation!)
oct_v3 = b3[1]
oct_12 = {
    'blk': oct_v3['blk'], 'me': oct_v3['me'], 'np': oct_v3['np'],
    'pats': oct_v3['pats'], 'stride': oct_v3['stride'],
    'phases': [oct_v3['phases'][ph // 2] for ph in range(12)],
    'nph': 12
}

final_boards = [b4[0], oct_12, b4[2]]
out = 'models/eval_20xu_v4_hybrid.bin'
with open(out, 'wb') as f:
    f.write(struct.pack('<4sBBB', b'OTHE', 4, 3, 12))
    for bd in final_boards:
        f.write(struct.pack('<QBB', bd['blk'], bd['me'], bd['np']))
        for plen, ns, sq in bd['pats']:
            f.write(struct.pack('<BB', plen, ns))
            f.write(sq)
        for sc, w in bd['phases']:
            f.write(sc)
            f.write(w)

import os, hashlib
sz = os.path.getsize(out)
h = hashlib.sha256(open(out, 'rb').read()).hexdigest()[:16]
print(f"PACKED HYBRID OK: {out} size={sz} ({sz/1048576:.2f} MB) sha256={h}")
print("  board 0 (4-Hole)    : OTHE v4 3x10-sq + 5x8-sq x 12ph")
print("  board 1 (Octagon-12): OTHE v3->v4 8x8-sq x 12ph (exact identity)")
print("  board 2 (Cross-16)  : OTHE v4 3x10-sq + 5x8-sq x 12ph")
