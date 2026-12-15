"""Counter-based uniforms keyed by (seed, position, stream).

`uniform(seed, pos, stream)` hashes the triple, packed as three little-endian uint64, with
blake2b (8-byte digest), and returns the top 53 bits of the digest (read big-endian) times
2**-53. The value is an exact float64 in [0, 1) and depends on nothing but the triple, so a
request's randomness does not change with batch composition, preemption or speculation depth.

Position convention: `pos` is the absolute position the token being chosen will occupy.
With `L` cached positions and pending token `x` at position `L`, draft token `d_i` occupies
position `L + i`, so its draft sample and its acceptance test both use `pos = L + i` (streams
1 and 2), and the token committed after `a` accepts uses `pos = L + a + 1` (stream 3). A plain
sampled token at position `t` uses `(seed, t, STREAM_TOKEN)`.
"""

import hashlib
import operator
import struct

import numpy as np

STREAM_TOKEN = 0
STREAM_DRAFT = 1
STREAM_ACCEPT = 2
STREAM_RESIDUAL = 3

_U64 = 2**64
_SCALE = 2.0**-53
_PACK = struct.Struct("<QQQ").pack


def _u64(name: str, v) -> int:
    if isinstance(v, bool):
        raise TypeError(f"{name} must be an integer, got bool")
    try:
        i = operator.index(v)
    except TypeError:
        raise TypeError(f"{name} must be an integer, got {type(v).__name__}") from None
    if not 0 <= i < _U64:
        raise ValueError(f"{name} must be in [0, 2**64), got {i}")
    return i


def uniform(seed: int, pos: int, stream: int) -> float:
    """Uniform in [0, 1) determined only by (seed, pos, stream)."""
    key = _PACK(_u64("seed", seed), _u64("pos", pos), _u64("stream", stream))
    digest = hashlib.blake2b(key, digest_size=8).digest()
    return (int.from_bytes(digest, "big") >> 11) * _SCALE


def uniforms(seed: int, positions, stream: int) -> np.ndarray:
    """`uniform(seed, p, stream)` for every p in `positions`, as a float64 array."""
    return np.array([uniform(seed, p, stream) for p in np.asarray(positions).ravel().tolist()],
                    dtype=np.float64)
