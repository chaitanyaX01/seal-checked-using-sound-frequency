"""Minimal, dependency-free QR Code SVG generator (Byte mode, Versions 1-6, EC Level M).

Covers URLs up to 106 UTF-8 bytes so the dashboard can render a scannable
Mobile Remote QR code without extra Python or JS dependencies.
"""
from __future__ import annotations

import html

# Version -> (size, data_codewords_M, ec_codewords_per_block_M, num_blocks_M, alignment_centers)
_VERSIONS: dict[int, tuple[int, int, int, int, list[int]]] = {
    1: (21, 16, 10, 1, []),
    2: (25, 28, 16, 1, [6, 18]),
    3: (29, 44, 26, 1, [6, 22]),
    4: (33, 64, 18, 2, [6, 26]),
    5: (37, 86, 24, 2, [6, 30]),
    6: (41, 108, 16, 4, [6, 34]),
}

# GF(256) with primitive polynomial 0x11D
_EXP = [0] * 512
_LOG = [0] * 256
_v = 1
for _i in range(255):
    _EXP[_i] = _v
    _LOG[_v] = _i
    _v <<= 1
    if _v & 0x100:
        _v ^= 0x11D
for _i in range(255, 512):
    _EXP[_i] = _EXP[_i - 255]


def _gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _EXP[_LOG[a] + _LOG[b]]


def _rs_gen_poly(degree: int) -> list[int]:
    poly = [1]
    for i in range(degree):
        nxt = [0] * (len(poly) + 1)
        root = _EXP[i]
        for j, coef in enumerate(poly):
            nxt[j] ^= coef
            nxt[j + 1] ^= _gf_mul(coef, root)
        poly = nxt
    return poly


def _rs_encode(data: list[int], ec_len: int) -> list[int]:
    gen = _rs_gen_poly(ec_len)
    buf = list(data) + [0] * ec_len
    for i in range(len(data)):
        factor = buf[i]
        if factor != 0:
            for j in range(1, len(gen)):
                buf[i + j] ^= _gf_mul(gen[j], factor)
    return buf[len(data):]


def _pick_version(byte_len: int) -> int:
    for ver, (_, cap_bytes, _, _, _) in _VERSIONS.items():
        # 4 bits mode + 8 bits length + payload + 4 bits terminator => <= cap_bytes * 8
        if 4 + 8 + byte_len * 8 <= cap_bytes * 8:
            return ver
    raise ValueError(f"Text too long for QR V1-V6 ({byte_len} bytes)")


def _encode_codewords(payload: bytes, ver: int) -> list[int]:
    _, data_cw, ec_per_blk, n_blk, _ = _VERSIONS[ver]
    bits: list[int] = []

    def push(val: int, width: int) -> None:
        for shift in range(width - 1, -1, -1):
            bits.append((val >> shift) & 1)

    push(0b0100, 4)  # Byte mode
    push(len(payload), 8)
    for b in payload:
        push(b, 8)
    # Terminator (up to 4 zeros)
    rem = data_cw * 8 - len(bits)
    push(0, min(4, max(0, rem)))
    # Pad to byte boundary
    while len(bits) % 8 != 0:
        bits.append(0)
    codewords = []
    for i in range(0, len(bits), 8):
        byte = 0
        for b in bits[i:i + 8]:
            byte = (byte << 1) | b
        codewords.append(byte)
    pad_bytes = (0xEC, 0x11)
    idx = 0
    while len(codewords) < data_cw:
        codewords.append(pad_bytes[idx % 2])
        idx += 1

    # Split into blocks (all versions 1..6 EC-M have equal block sizes!)
    blk_size = data_cw // n_blk
    data_blocks: list[list[int]] = []
    ec_blocks: list[list[int]] = []
    for b_i in range(n_blk):
        blk = codewords[b_i * blk_size:(b_i + 1) * blk_size]
        data_blocks.append(blk)
        ec_blocks.append(_rs_encode(blk, ec_per_blk))

    interleaved: list[int] = []
    for i in range(blk_size):
        for blk in data_blocks:
            interleaved.append(blk[i])
    for i in range(ec_per_blk):
        for ec in ec_blocks:
            interleaved.append(ec[i])
    return interleaved


def _build_matrix(ver: int) -> tuple[list[list[int | None]], list[list[bool]]]:
    size, _, _, _, align = _VERSIONS[ver]
    mat: list[list[int | None]] = [[None] * size for _ in range(size)]
    func: list[list[bool]] = [[False] * size for _ in range(size)]

    def set_func(r: int, c: int, val: int) -> None:
        mat[r][c] = val
        func[r][c] = True

    def place_finder(top: int, left: int) -> None:
        for dr in range(-1, 8):
            for dc in range(-1, 8):
                r, c = top + dr, left + dc
                if not (0 <= r < size and 0 <= c < size):
                    continue
                if 0 <= dr <= 6 and 0 <= dc <= 6:
                    dark = (dr in (0, 6) or dc in (0, 6) or (2 <= dr <= 4 and 2 <= dc <= 4))
                    set_func(r, c, 1 if dark else 0)
                else:
                    set_func(r, c, 0)

    place_finder(0, 0)
    place_finder(0, size - 7)
    place_finder(size - 7, 0)

    # Alignment patterns
    for ar in align:
        for ac in align:
            if func[ar][ac]:
                continue
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    dark = max(abs(dr), abs(dc)) != 1
                    set_func(ar + dr, ac + dc, 1 if dark else 0)

    # Timing patterns
    for i in range(8, size - 8):
        val = 1 if i % 2 == 0 else 0
        if not func[6][i]:
            set_func(6, i, val)
        if not func[i][6]:
            set_func(i, 6, val)

    # Dark module + reserve format info areas
    set_func(size - 8, 8, 1)
    for i in range(9):
        if not func[8][i]:
            set_func(8, i, 0)
        if not func[i][8]:
            set_func(i, 8, 0)
    for i in range(size - 8, size):
        if not func[8][i]:
            set_func(8, i, 0)
    for i in range(size - 7, size):
        if not func[i][8]:
            set_func(i, 8, 0)

    return mat, func


def _place_data(mat: list[list[int | None]], func: list[list[bool]], codewords: list[int]) -> None:
    size = len(mat)
    bits: list[int] = []
    for cw in codewords:
        for shift in range(7, -1, -1):
            bits.append((cw >> shift) & 1)

    bit_idx = 0
    up = True
    col = size - 1
    while col > 0:
        if col == 6:
            col -= 1
        rows = range(size - 1, -1, -1) if up else range(size)
        for r in rows:
            for dc in (0, -1):
                c = col + dc
                if not func[r][c]:
                    mat[r][c] = bits[bit_idx] if bit_idx < len(bits) else 0
                    bit_idx += 1
        up = not up
        col -= 2


def _mask_fn(mask_id: int, r: int, c: int) -> bool:
    if mask_id == 0:
        return (r + c) % 2 == 0
    if mask_id == 1:
        return r % 2 == 0
    if mask_id == 2:
        return c % 3 == 0
    if mask_id == 3:
        return (r + c) % 3 == 0
    if mask_id == 4:
        return (r // 2 + c // 3) % 2 == 0
    if mask_id == 5:
        return (r * c) % 2 + (r * c) % 3 == 0
    if mask_id == 6:
        return ((r * c) % 2 + (r * c) % 3) % 2 == 0
    return ((r + c) % 2 + (r * c) % 3) % 2 == 0


def _format_bits(mask_id: int) -> int:
    # EC Level M = 00
    data = (0b00 << 3) | mask_id
    rem = data << 10
    poly = 0b10100110111
    for i in range(14, 9, -1):
        if rem & (1 << i):
            rem ^= poly << (i - 10)
    return ((data << 10) | rem) ^ 0b101010000010010


def _apply_format(mat: list[list[int]], mask_id: int) -> None:
    size = len(mat)
    fmt = _format_bits(mask_id)
    bits = [(fmt >> i) & 1 for i in range(15)]

    # Top-left horizontal & vertical
    coords1 = [(8, 0), (8, 1), (8, 2), (8, 3), (8, 4), (8, 5), (8, 7), (8, 8),
               (7, 8), (5, 8), (4, 8), (3, 8), (2, 8), (1, 8), (0, 8)]
    for i, (r, c) in enumerate(coords1):
        mat[r][c] = bits[14 - i]

    # Top-right & bottom-left
    coords2 = [(size - 1, 8), (size - 2, 8), (size - 3, 8), (size - 4, 8),
               (size - 5, 8), (size - 6, 8), (size - 7, 8),
               (8, size - 8), (8, size - 7), (8, size - 6), (8, size - 5),
               (8, size - 4), (8, size - 3), (8, size - 2), (8, size - 1)]
    for i, (r, c) in enumerate(coords2):
        mat[r][c] = bits[14 - i]


def _penalty(mat: list[list[int]]) -> int:
    n = len(mat)
    score = 0
    # Rule 1: runs of >= 5
    for line in mat:
        run = 1
        for i in range(1, n):
            if line[i] == line[i - 1]:
                run += 1
            else:
                if run >= 5:
                    score += run - 2
                run = 1
        if run >= 5:
            score += run - 2
    for c in range(n):
        run = 1
        for r in range(1, n):
            if mat[r][c] == mat[r - 1][c]:
                run += 1
            else:
                if run >= 5:
                    score += run - 2
                run = 1
        if run >= 5:
            score += run - 2
    # Rule 2: 2x2 blocks
    for r in range(n - 1):
        for c in range(n - 1):
            v = mat[r][c]
            if v == mat[r][c + 1] == mat[r + 1][c] == mat[r + 1][c + 1]:
                score += 3
    # Rule 3: finder-like patterns
    p1 = [1, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0]
    p2 = [0, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1]
    for r in range(n):
        for c in range(n - 10):
            sl = mat[r][c:c + 11]
            if sl == p1 or sl == p2:
                score += 40
    for c in range(n):
        for r in range(n - 10):
            sl = [mat[r + k][c] for k in range(11)]
            if sl == p1 or sl == p2:
                score += 40
    # Rule 4: balance
    dark = sum(sum(row) for row in mat)
    pct = (dark * 100) // (n * n)
    score += min(abs(pct - 50) // 5, abs((pct + 4) // 5 * 5 - 50) // 5) * 10
    return score


def qr_matrix(text: str) -> list[list[int]]:
    """Return a 2D matrix (1 = dark, 0 = light) encoding ``text``."""
    payload = text.encode("utf-8")
    ver = _pick_version(len(payload))
    codewords = _encode_codewords(payload, ver)
    base, func = _build_matrix(ver)
    _place_data(base, func, codewords)

    best_mat: list[list[int]] | None = None
    best_score = 10**9
    for mask_id in range(8):
        cand = [
            [
                (base[r][c] if func[r][c] else (base[r][c] ^ (1 if _mask_fn(mask_id, r, c) else 0)))  # type: ignore[operator]
                for c in range(len(base))
            ]
            for r in range(len(base))
        ]
        _apply_format(cand, mask_id)
        sc = _penalty(cand)
        if sc < best_score:
            best_score = sc
            best_mat = cand
    assert best_mat is not None
    return best_mat


def qr_svg(text: str, box: int = 8, border: int = 3) -> str:
    """Render ``text`` as a crisp, self-contained SVG QR code."""
    mat = qr_matrix(text)
    n = len(mat)
    dim = (n + 2 * border) * box
    rects = []
    for r, row in enumerate(mat):
        for c, val in enumerate(row):
            if val:
                x = (c + border) * box
                y = (r + border) * box
                rects.append(f'<rect x="{x}" y="{y}" width="{box}" height="{box}"/>')
    escaped = html.escape(text, quote=True)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {dim} {dim}" '
        f'width="100%" height="100%" role="img" aria-label="QR code for {escaped}">'
        f'<rect width="{dim}" height="{dim}" fill="#ffffff" rx="12"/>'
        f'<g fill="#0f172a">{"".join(rects)}</g></svg>'
    )
