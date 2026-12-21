```markdown
# A Hybrid Fibonacci–Lucas Matrix Framework for IoT Telemetry Security

Reference Python implementation accompanying the manuscript **"A Hybrid Fibonacci-Lucas Matrix Approach for Cryptographic Security"**, providing a dual-stage matrix-based encoding, decoding, and conditional error-recovery pipeline over $\mathbb{Z}_{41}$.

## Requirements

- Python 3.9+
- `numpy`

```bash
pip install numpy

```

## Usage

```python
import datetime
from z41_hybrid_codec import encrypt_telemetry, decrypt_telemetry, mod41

key = b"demo-session-key-32-bytes-long!"
scenario_date = datetime.date(2026, 10, 15)
message = "T:13.1 H:92.9 A:17 S:86 L:720"

# Encode & decode
packet = encrypt_telemetry(message, key, scenario_date)
recovered = decrypt_telemetry(packet, key, scenario_date)
assert recovered == message

# Conditional single-entry recovery (when corrupted coordinate gamma=3 is known)
noisy_packet = {
    **packet,
    "payloads": [
        {
            **packet["payloads"][0],
            "v": [
                *packet["payloads"][0]["v"][:3],
                mod41(packet["payloads"][0]["v"][3] + 15),
                *packet["payloads"][0]["v"][4:],
            ],
        },
        *packet["payloads"][1:],
    ],
}
repaired = decrypt_telemetry(noisy_packet, key, scenario_date, known_errors={0: 3})
assert repaired == message

```

## Notes

* Uses the 41-character alphabet `" ABCDEFGHIJKLMNOPQRSTUVWXYZ.,:!0123456789"` over $\mathbb{Z}_{41}$.
* `session_key` must be kept secret and unique per session; date parameter `n` and traversal routes are public.
* Single Lucas parity guarantees detection of nonzero single-spatial-entry errors (when intact) and exact correction only when the corrupted coordinate is supplied externally.
* Determinant symbols, parity symbols, fallback flags, and original length `k` should be protected by transport framing or AEAD in deployment.

## Authors

* **Fikri Köken** — Necmettin Erbakan University, Konya, Türkiye
* **Halime Ergün** — Necmettin Erbakan University, Konya, Türkiye
* **Yunus Emre Göktepe** — Necmettin Erbakan University, Konya, Türkiye
* **Mehmet Emin Ergün** — Alanya Alaaddin Keykubat University, Antalya, Türkiye

```

```
