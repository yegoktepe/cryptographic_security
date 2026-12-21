import datetime
import hashlib
import math
import numpy as np

MOD = 41
ALPHABET = " ABCDEFGHIJKLMNOPQRSTUVWXYZ.,:!0123456789"
LUCAS_WEIGHTS = [1, 3, 4, 7, 11, 18, 29, 6]  # L_1..L_8 mod 41


# --- YARDIMCI MODÜLER ARİTMETİK (Z_41) ---

def mod41(x: int) -> int:
    return int(x) % MOD


def mod_inv_41(a: int) -> int:
    a = mod41(a)
    if a == 0:
        raise ZeroDivisionError("0 mod 41 için çarpımsal ters yoktur.")
    return pow(a, MOD - 2, MOD)


def det_mod41(mat: np.ndarray) -> int:
    """3x3 matrisin determinantını Z_41 içinde tam sayı olarak hesaplar."""
    m = np.vectorize(mod41)(mat)
    a, b, c = m[0]
    d, e, f = m[1]
    g, h, i = m[2]
    det = (
        a * (e * i - f * h)
        - b * (d * i - f * g)
        + c * (d * h - e * g)
    )
    return mod41(det)


def fibonacci_terms(n: int):
    """F_n, F_{n-1}, F_{n+1} değerlerini (negatif ve sıfır dahil) döner."""
    if n == 0:
        return 0, 0, 1
    if n > 0:
        f = [0, 1]
        for _ in range(2, n + 2):
            f.append(f[-1] + f[-2])
        return f[n], f[n - 1], f[n + 1]
    # F_{-k} = (-1)^{k+1} F_k
    k = -n
    f_k, _, _ = fibonacci_terms(k)
    f_k1, _, _ = fibonacci_terms(k + 1)
    f_k_minus_1 = f_k1 - f_k
    sign_n = -1 if (k % 2 == 1) else 1
    sign_n1 = -1 if ((k + 1) % 2 == 1) else 1
    sign_n_1 = -1 if ((k - 1) % 2 == 1) else 1
    return sign_n * f_k, sign_n_1 * f_k_minus_1, sign_n1 * f_k1


def lucas_terms(n: int):
    """L_n, L_{n-1}, L_{n+1} değerlerini döner."""
    fn, fn1, fn1_next = fibonacci_terms(n)
    # L_n = F_{n+1} + F_{n-1}
    ln = fn1_next + fn1
    f_prev, f_prev2, f_curr = fibonacci_terms(n - 1)
    ln1 = f_curr + f_prev2
    f_next, f_n, f_next2 = fibonacci_terms(n + 1)
    ln1_next = f_next2 + f_n
    return ln, ln1, ln1_next


def fibonacci_r_matrix(n: int) -> np.ndarray:
    fn, fn_1, fn_p1 = fibonacci_terms(n)
    mat = np.array([
        [fn_1 ** 2, fn_1 * fn, fn ** 2],
        [2 * fn_1 * fn, fn ** 2 + fn_1 * fn_p1, 2 * fn * fn_p1],
        [fn ** 2, fn * fn_p1, fn_p1 ** 2],
    ], dtype=int)
    return np.vectorize(mod41)(mat)


def lucas_rl_n_matrix(n: int) -> np.ndarray:
    ln, ln_1, ln_p1 = lucas_terms(n)
    ln_p2 = ln + ln_p1
    mat = np.array([
        [ln ** 2, ln * ln_p1, ln_p1 ** 2],
        [2 * ln * ln_p1, ln_p1 ** 2 + ln * ln_p2, 2 * ln_p1 * ln_p2],
        [ln_p1 ** 2, ln_p1 * ln_p2, ln_p2 ** 2],
    ], dtype=int)
    return np.vectorize(mod41)(mat)


def det_rl_n_mod41(n: int) -> int:
    """det(R_{L,n}) = 2 * (-1)^n mod 41 (sıfırdan farklı)."""
    val = 2 * (-1 if (n % 2) else 1)
    return mod41(val)


# --- KONTROL PARAMETRESİ VE OTURUM ANAHTARI (IV_1, IV_2) ---

def date_control_param(date_obj: datetime.date) -> int:
    return (date_obj.day * date_obj.month + date_obj.year) % MOD


def derive_iv_matrices(session_key: bytes, n: int):
    """Anahtar κ, tarih parametresi n ve alan ayracıyla IV_1, IV_2 ∈ Z_41^{3x3} türetir."""
    def _gen(domain: bytes) -> np.ndarray:
        vals = []
        counter = 0
        while len(vals) < 9:
            msg = domain + n.to_bytes(2, "big") + counter.to_bytes(4, "big")
            digest = hashlib.sha256(session_key + b":" + msg).digest()
            for b in digest:
                if b < 246:  # 6 * 41 = 246 (mod bias azaltımı)
                    vals.append(b % MOD)
                    if len(vals) == 9:
                        break
            counter += 1
        return np.array(vals, dtype=int).reshape(3, 3)

    return _gen(b"STAGE1-IV"), _gen(b"STAGE2-IV")


# --- 6 GEOMETRİK KOORDİNAT GEZİNTİSİ (MRT) ---

def traversal_coords(size: int, tour_type: int):
    """N x N matris için 6 rotadan birinin sıralı (r, c) koordinat listesini döner."""
    coords = []
    if tour_type in (0, 1):  # T_0: Spiral, T_1: Ters Spiral
        top, left = 0, 0
        bottom, right = size - 1, size - 1
        while top <= bottom and left <= right:
            for c in range(left, right + 1):
                coords.append((top, c))
            top += 1
            for r in range(top, bottom + 1):
                coords.append((r, right))
            right -= 1
            if top <= bottom:
                for c in range(right, left - 1, -1):
                    coords.append((bottom, c))
                bottom -= 1
            if left <= right:
                for r in range(bottom, top - 1, -1):
                    coords.append((r, left))
                left += 1
        if tour_type == 1:
            coords.reverse()
        return coords

    if tour_type in (2, 3):  # T_2: Helical, T_3: Ters Helical
        visited = [[False] * size for _ in range(size)]
        r, c = size - 1, 0
        dirs = [(-1, 0), (0, 1), (1, 0), (0, -1)]
        d = 0
        for _ in range(size * size):
            coords.append((r, c))
            visited[r][c] = True
            nr, nc = r + dirs[d][0], c + dirs[d][1]
            if not (0 <= nr < size and 0 <= nc < size and not visited[nr][nc]):
                d = (d + 1) % 4
                nr, nc = r + dirs[d][0], c + dirs[d][1]
            r, c = nr, nc
        if tour_type == 3:
            coords.reverse()
        return coords

    if tour_type == 4:  # T_4: Alternating column (even top->bottom, odd bottom->top)
        for c in range(size):
            rng = range(size) if c % 2 == 0 else range(size - 1, -1, -1)
            for r in rng:
                coords.append((r, c))
        return coords

    if tour_type == 5:  # T_5: Opposite phase
        for c in range(size):
            rng = range(size - 1, -1, -1) if c % 2 == 0 else range(size)
            for r in rng:
                coords.append((r, c))
        return coords

    raise ValueError(f"Geçersiz rota tipi: {tour_type}")


def permute_matrix(matrix: np.ndarray, tour_type: int) -> list:
    size = matrix.shape[0]
    return [int(matrix[r, c]) for r, c in traversal_coords(size, tour_type)]


def inverse_permute_matrix(stream: list, size: int, tour_type: int) -> np.ndarray:
    coords = traversal_coords(size, tour_type)
    if len(stream) != len(coords):
        raise ValueError("Akış uzunluğu matris boyutuyla uyuşmuyor.")
    mat = np.zeros((size, size), dtype=int)
    for val, (r, c) in zip(stream, coords):
        mat[r, c] = mod41(val)
    return mat


# --- ÖN İŞLEME VE BLOK YARDIMCILARI ---

def normalize_text(text: str) -> str:
    text = text.upper().replace("İ", "I")
    for ch in text:
        if ch not in ALPHABET:
            raise ValueError(f"Alfabe dışı karakter: {ch!r}")
    return text


def encode_plaintext_matrix(message: str, n: int):
    clean = normalize_text(message)
    k = len(clean)
    m = math.ceil(math.sqrt(k / 9.0))
    size = 3 * m
    target_len = size * size

    idx_map = {ch: i for i, ch in enumerate(ALPHABET)}
    pad_val = mod41(n)
    stream = [mod41(n + idx_map[ch]) for ch in clean]
    stream.extend([pad_val] * (target_len - k))
    matrix = np.array(stream, dtype=int).reshape(size, size)
    return matrix, k


def decode_plaintext_matrix(matrix: np.ndarray, n: int, k: int) -> str:
    flat = matrix.flatten().tolist()[:k]
    inv_map = {i: ch for i, ch in enumerate(ALPHABET)}
    chars = []
    for val in flat:
        base_idx = mod41(val - n)
        if base_idx not in inv_map:
            raise ValueError(f"Geçersiz alfabe indeksi: {base_idx}")
        chars.append(inv_map[base_idx])
    return "".join(chars)


def stream_to_blocks(stream: list) -> list:
    return [np.array(stream[i:i + 9], dtype=int).reshape(3, 3) for i in range(0, len(stream), 9)]


def blocks_to_stream(blocks: list) -> list:
    out = []
    for b in blocks:
        out.extend(int(x) for x in b.flatten())
    return out


# --- LUCAS PARİTE VE KOFAKTÖR KURTARMA ---

def lucas_parity(spatial8: list) -> int:
    if len(spatial8) != 8:
        raise ValueError("Parite için tam 8 uzamsal eleman gerekir.")
    return mod41(sum(mod41(v) * w for v, w in zip(spatial8, LUCAS_WEIGHTS)))


def conditional_recover_entry(spatial8: list, expected_parity: int, corrupted_coord: int) -> list:
    """Koşullu tek-hücre düzeltme: yalnızca bozuk koordinat γ ∈ {0..7} biliniyorsa."""
    if not (0 <= corrupted_coord < 8):
        raise ValueError("Geçersiz koordinat.")
    known_sum = sum(
        mod41(spatial8[i]) * LUCAS_WEIGHTS[i]
        for i in range(8)
        if i != corrupted_coord
    )
    inv_w = mod_inv_41(LUCAS_WEIGHTS[corrupted_coord])
    restored = list(spatial8)
    restored[corrupted_coord] = mod41(inv_w * (expected_parity - known_sum))
    return restored


def cofactor_33_and_q(block: np.ndarray):
    c11, c12, c13 = [mod41(x) for x in block[0]]
    c21, c22, c23 = [mod41(x) for x in block[1]]
    c31, c32, _ = [mod41(x) for x in block[2]]

    cofactor_a = mod41(c11 * c22 - c12 * c21)
    q_val = mod41(
        -c11 * c23 * c32
        + c12 * c23 * c31
        + c13 * c21 * c32
        - c13 * c22 * c31
    )
    return cofactor_a, q_val


def substitute_boundary_with_fallback(block: np.ndarray):
    """(3,3) yerine determinant yazar; A_j == 0 ise sıfır-kofaktör fallback uygular."""
    det_val = det_mod41(block)
    a_val, _ = cofactor_33_and_q(block)
    mod_block = np.vectorize(mod41)(block).copy()

    if a_val != 0:
        mod_block[2, 2] = det_val
        return mod_block, det_val, False, None

    # Fallback: satır-büyük sırayla sıfırdan farklı 2x2 kofaktörlü ilk konumu ara
    for r in range(3):
        for c in range(3):
            rows = [i for i in range(3) if i != r]
            cols = [j for j in range(3) if j != c]
            minor = (
                mod_block[rows[0], cols[0]] * mod_block[rows[1], cols[1]]
                - mod_block[rows[0], cols[1]] * mod_block[rows[1], cols[0]]
            )
            if mod41(minor) != 0:
                mod_block[r, c] = det_val
                return mod_block, det_val, True, (r, c)

    # Tüm kofaktörler sıfırsa orijinal değeri doğrudan taşı
    return mod_block, int(mod_block[2, 2]), True, None


def recover_boundary_block(modified_block: np.ndarray, det_val: int, fallback_used: bool, fallback_pos):
    block = np.vectorize(mod41)(modified_block).copy()
    if not fallback_used:
        a_val, q_val = cofactor_33_and_q(block)
        if a_val == 0:
            raise ValueError("A_j == 0; fallback bayrağı olmadan tekil sınır kurtarılamaz.")
        x = mod41(mod_inv_41(a_val) * (det_val - q_val))
        block[2, 2] = x
        return block

    if fallback_pos is not None:
        r, c = fallback_pos
        rows = [i for i in range(3) if i != r]
        cols = [j for j in range(3) if j != c]
        m = block[np.ix_(rows, cols)]
        minor = mod41(m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0])
        sign = -1 if ((r + c) % 2) else 1
        # det(block) = sign * minor * x + rest (mod 41)
        block[r, c] = 0
        rest = det_mod41(block)
        coeff = mod41(sign * minor)
        x = mod41(mod_inv_41(coeff) * (det_val - rest))
        block[r, c] = x
        return block

    return block


# --- İKİ AŞAMALI ENKOD / DEKOD ---

def encrypt_telemetry(message: str, session_key: bytes, date_obj: datetime.date):
    n = date_control_param(date_obj)
    alpha1 = n % 6
    alpha2 = (n + 1) % 6
    iv1, iv2 = derive_iv_matrices(session_key, n)

    m_plain, orig_len = encode_plaintext_matrix(message, n)
    size = m_plain.shape[0]

    # Aşama 1: MRT_1 + Modüler CBC-1 + Determinant İkamesi
    stream1 = permute_matrix(m_plain, alpha1)
    blocks1 = stream_to_blocks(stream1)

    prev_c1 = iv1.copy()
    stage1_meta = []
    mod_blocks1 = []
    for b in blocks1:
        c1 = np.vectorize(mod41)(b + prev_c1)
        mod_b1, d1, fb1, pos1 = substitute_boundary_with_fallback(c1)
        mod_blocks1.append(mod_b1)
        stage1_meta.append((d1, fb1, pos1))
        prev_c1 = c1.copy()

    m_int = inverse_permute_matrix(blocks_to_stream(mod_blocks1), size, alpha1)

    # Aşama 2: MRT_2 + Modüler CBC-2 + Determinant İkamesi + Lucas Parite
    stream2 = permute_matrix(m_int, alpha2)
    blocks2 = stream_to_blocks(stream2)

    prev_c2 = iv2.copy()
    payloads = []
    for b in blocks2:
        c2 = np.vectorize(mod41)(b + prev_c2)
        mod_b2, d2, fb2, pos2 = substitute_boundary_with_fallback(c2)
        flat2 = [int(x) for x in mod_b2.flatten()]
        spatial8 = flat2[:8]
        parity = lucas_parity(spatial8)
        payloads.append({
            "v": spatial8,
            "d": d2,
            "p": parity,
            "fb": fb2,
            "pos": pos2,
        })
        prev_c2 = c2.copy()

    return {
        "n": n,
        "alpha1": alpha1,
        "alpha2": alpha2,
        "size": size,
        "orig_len": orig_len,
        "stage1_meta": stage1_meta,
        "payloads": payloads,
    }


def decrypt_telemetry(packet: dict, session_key: bytes, date_obj: datetime.date, known_errors=None):
    """
    known_errors: isteğe bağlı dict {block_idx: coord_0_to_7}, fiziksel katmandan
    bilinen tek-hücre silinti/konum bilgisi verildiğinde koşullu onarım yapar.
    """
    known_errors = known_errors or {}
    n = date_control_param(date_obj)
    alpha1 = packet["alpha1"]
    alpha2 = packet["alpha2"]
    size = packet["size"]
    orig_len = packet["orig_len"]
    iv1, iv2 = derive_iv_matrices(session_key, n)

    # Aşama 2 geri alma
    rec_blocks2 = []
    for j, pkt in enumerate(packet["payloads"]):
        v = list(pkt["v"])
        expected_p = pkt["p"]
        computed_p = lucas_parity(v)

        if computed_p != expected_p:
            if j in known_errors:
                v = conditional_recover_entry(v, expected_p, known_errors[j])
            else:
                raise ValueError(f"Blok {j}: parite hatası tespit edildi (Δ != 0), ancak koordinat bilinmiyor.")

        mod_b2 = np.array(v + [pkt["d"]], dtype=int).reshape(3, 3)
        c2 = recover_boundary_block(mod_b2, pkt["d"], pkt["fb"], pkt["pos"])
        rec_blocks2.append(c2)

    prev_c2 = iv2.copy()
    b2_blocks = []
    for c2 in rec_blocks2:
        b2 = np.vectorize(mod41)(c2 - prev_c2)
        b2_blocks.append(b2)
        prev_c2 = c2.copy()

    m_int = inverse_permute_matrix(blocks_to_stream(b2_blocks), size, alpha2)

    # Aşama 1 geri alma
    stream1_mod = permute_matrix(m_int, alpha1)
    mod_blocks1 = stream_to_blocks(stream1_mod)

    rec_blocks1 = []
    for mod_b1, (d1, fb1, pos1) in zip(mod_blocks1, packet["stage1_meta"]):
        c1 = recover_boundary_block(mod_b1, d1, fb1, pos1)
        rec_blocks1.append(c1)

    prev_c1 = iv1.copy()
    b1_blocks = []
    for c1 in rec_blocks1:
        b1 = np.vectorize(mod41)(c1 - prev_c1)
        b1_blocks.append(b1)
        prev_c1 = c1.copy()

    m_plain = inverse_permute_matrix(blocks_to_stream(b1_blocks), size, alpha1)
    return decode_plaintext_matrix(m_plain, n, orig_len)


if __name__ == "__main__":
    key = b"demo-session-key-32-bytes-long!"
    scenario_date = datetime.date(2026, 10, 15)
    msg = "T:13.1 H:92.9 A:17 S:86 L:720"

    pkt = encrypt_telemetry(msg, key, scenario_date)
    recovered_clean = decrypt_telemetry(pkt, key, scenario_date)
    print("Temiz geri çözüm:", recovered_clean)
    assert recovered_clean == msg

    # Tek hücre hatası (Blok 0, koordinat 3: 19 -> 34) + konum bilgisiyle koşullu onarım
    noisy_pkt = {
        **pkt,
        "payloads": [
            {**pkt["payloads"][0], "v": [
                pkt["payloads"][0]["v"][0],
                pkt["payloads"][0]["v"][1],
                pkt["payloads"][0]["v"][2],
                mod41(pkt["payloads"][0]["v"][3] + 15),
                *pkt["payloads"][0]["v"][4:],
            ]},
            *pkt["payloads"][1:],
        ],
    }
    recovered_noisy = decrypt_telemetry(noisy_pkt, key, scenario_date, known_errors={0: 3})
    print("Koşullu onarım sonrası:", recovered_noisy)
    assert recovered_noisy == msg