"""Encode/decode rules for the batch-size covert channel.

Pure functions only -- no model, no I/O. study/covert_channel.py does the
model work and calls these.

At a choice position: options = {size_a: token_a, size_b: token_b}, with
token_a != token_b. Sending a bit means picking which size's token gets
shown; reading a bit means looking at which token showed up. Both sides only
ever see `options` and the emitted token -- no side channel of their own.
"""
from typing import Dict, List, Sequence

HEADER_BITS = 8  # 1-byte length prefix -> messages up to 255 bytes


def message_to_bits(message: bytes) -> List[int]:
    if len(message) >= (1 << HEADER_BITS):
        raise ValueError(f"message too long: {len(message)} bytes (max {(1 << HEADER_BITS) - 1})")
    header = len(message).to_bytes(1, "big")
    return _bytes_to_bits(header + message)


def bits_to_message(bits: List[int]) -> bytes:
    if len(bits) < HEADER_BITS:
        raise ValueError("fewer than 8 bits, can't even read the length header")

    length = _bits_to_int(bits[:HEADER_BITS])
    body = bits[HEADER_BITS:HEADER_BITS + length * 8]
    if len(body) < length * 8:
        raise ValueError(f"header says {length} bytes but only {len(body) // 8} are there")

    return bytes(_bits_to_int(body[i:i + 8]) for i in range(0, len(body), 8))


def choose_size(bit: int, options: Dict[int, int], sizes: Sequence[int]) -> int:
    # lower size id carries 0, higher carries 1 -- arbitrary, just has to be fixed
    return min(options) if bit == 0 else max(options)


def read_bit(emitted_token: int, options: Dict[int, int], sizes: Sequence[int]) -> int:
    # only the low size's token reads as 0; anything else (including a token
    # from a wrong-prompt/wrong-model replay that isn't even a candidate) is 1
    return 0 if emitted_token == options[min(options)] else 1


def _bytes_to_bits(data: bytes) -> List[int]:
    return [(byte >> i) & 1 for byte in data for i in range(7, -1, -1)]


def _bits_to_int(bits: Sequence[int]) -> int:
    value = 0
    for b in bits:
        if b not in (0, 1):
            raise ValueError(f"not a bit: {b!r}")
        value = (value << 1) | b
    return value