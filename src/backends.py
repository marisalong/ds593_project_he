"""
backends.py

    scheme                  short name, e.g. "ckks" or "paillier"
    supports_server_dots    True if the server can multiply two ciphertexts
    public_context()        bytes the collaborator needs (no secret key)
    encrypt_column(values)  np.ndarray of floats -> list of serialisable ciphertexts
    decrypt(enc_stats)      {key: serialised ciphertext} -> {key: float}
"""
import json

import numpy as np
import tenseal as ts
from phe import paillier, util


class CKKSBackend:
    scheme = "ckks"
    supports_server_dots = True

    def __init__(self, poly_modulus_degree=8192, coeff_mod_bit_sizes=(60, 40, 40, 60),
                 global_scale=2 ** 40, batched=True):
        self.context = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=poly_modulus_degree,
            coeff_mod_bit_sizes=list(coeff_mod_bit_sizes),
        )
        self.context.global_scale = global_scale
        self.context.generate_galois_keys()  # for rotations
        self.slots = poly_modulus_degree // 2
        self.batched = batched

    def public_context(self):
        return self.context.serialize(save_secret_key=False)

    def encrypt_column(self, values):
        """One packed ciphertext per `slots` rows."""
        if self.batched:
            # Zero-pad to a multiple of `slots` so every chunk has the same size:
            # the collaborator adds chunks element-wise, which fails on a shorter
            # last chunk (n > slots). Zeros don't change sums or dot products.
            values = np.pad(np.asarray(values, dtype=float), (0, -len(values) % self.slots))
            return [
                ts.ckks_vector(self.context, values[i:i + self.slots].tolist()).serialize()
                for i in range(0, len(values), self.slots)
            ]
        return [
            ts.ckks_vector(self.context, [float(v)]).serialize()
            for v in values
        ]

    def decrypt(self, encrypted_stats):
        return {k: ts.ckks_vector_from(self.context, b).decrypt()[0]
                for k, b in encrypted_stats.items()}

class PaillierBackend:
    """
    Additive-only, integer-only, so:
      - every column (including derived products) is fixed-point encoded
        independently at 10**decimals (see encoding.py)
      - no slot packing: one ciphertext per row per term
      - the server may only add ciphertexts, so supports_server_dots is False

    Ciphertexts are serialised as (ciphertext_int, exponent) tuples.
    """
    scheme = "paillier"
    supports_server_dots = False

    def __init__(self, key_length=2048, decimals=3):
        active = getattr(util, "HAVE_GMP", None)
        if not bool(active): # Raises error because very slow without the gmp speedups in C
            raise RuntimeError(
                "install/uninstall gmpy2 and run this experiment in a fresh process"
            )
        self.decimals = decimals
        self._paillier = paillier
        self.public_key, self._private_key = paillier.generate_paillier_keypair(n_length=key_length)

    def public_context(self):
        return json.dumps({"scheme": self.scheme, "n": str(self.public_key.n)}).encode()
    
    def encrypt_column(self, values):
        out = []
        for v in encode(values, self.decimals):
            c = self.public_key.encrypt(v)
            out.append((c.ciphertext(), c.exponent))
        return out

    def decrypt(self, encrypted_stats):
        res = {}
        for k, (ct, exp) in encrypted_stats.items():
            enc = self._paillier.EncryptedNumber(self.public_key, ct, exp)
            res[k] = decode(self._private_key.decrypt(enc), self.decimals)
        return res


class PaillierPackedBackend:
    """
    Paillier with slot packing (variant D). PaillierBackend above is unchanged.

    A 2048-bit plaintext holds k fixed-point values of `slot_bits` bits each:
        m = v_0 + v_1 * 2^b + ... + v_{k-1} * 2^((k-1)b)
    Adding two ciphertexts adds the plaintexts, so every slot is summed separately,
    as long as no slot sum needs more than b bits. Values are signed (two's complement
    in each slot), so negative numbers need no offset.

    The collaborator needs no changes: ciphertexts are ordinary phe EncryptedNumbers
    with exponent 0, and Collaborator._sum_paillier just adds them. The owner decrypts
    one big integer per statistic, splits it into slots, and adds the slots.

    slot_bits is chosen so that a slot can hold the sum of ceil(max_rows / k) values of
    size max_abs * 10**decimals. encrypt_column raises instead of silently overflowing
    if a value or the row count is outside those limits.
    """
    scheme = "paillier_packed"
    supports_server_dots = False
    GUARD_BITS = 8  # keep the packed integer well below the modulus n

    def __init__(self, key_length=2048, decimals=3, max_abs=10_000, max_rows=100_000):
        active = getattr(util, "HAVE_GMP", None)
        if not bool(active):
            raise RuntimeError(
                "install/uninstall gmpy2 and run this experiment in a fresh process"
            )
        self.decimals = decimals
        self.max_rows = max_rows
        self.max_enc = int(np.ceil(max_abs * 10 ** decimals))  # largest |encoded value|
        self.public_key, self._private_key = paillier.generate_paillier_keypair(n_length=key_length)
        self.slot_bits, self.slots = self._layout(key_length - self.GUARD_BITS)

    def _layout(self, usable_bits):
        """Smallest slot width b whose slot can hold the sum of all rows that land in it."""
        for b in range(2, usable_bits + 1):
            k = usable_bits // b
            rows_per_slot = -(-self.max_rows // k)  # ceil
            if self.max_enc * rows_per_slot < 2 ** (b - 1):  # signed: one bit for the sign
                return b, k
        raise ValueError("max_abs and max_rows are too large to pack")

    def public_context(self):
        return json.dumps({"scheme": self.scheme, "n": str(self.public_key.n)}).encode()

    def encrypt_column(self, values):
        ints = encode(values, self.decimals)
        if len(ints) > self.max_rows:
            raise ValueError(f"{len(ints)} rows > max_rows={self.max_rows}: slots could overflow")
        worst = max((abs(v) for v in ints), default=0)
        if worst > self.max_enc:
            raise ValueError(f"value {worst / 10 ** self.decimals} is outside max_abs: slots could overflow")
        out = []
        for i in range(0, len(ints), self.slots):
            m = 0
            for j, v in enumerate(ints[i:i + self.slots]):
                m += v << (self.slot_bits * j)
            ct = self.public_key.raw_encrypt(m % self.public_key.n)  # randomised (fresh r)
            out.append((ct, 0))
        return out

    def unpack_slots(self, m):
        """Decrypted packed integer -> list of its signed slot values (slot 0 first)."""
        n = self.public_key.n
        if m > n // 2:  # the packed value itself is negative
            m -= n
        mask, half, out = (1 << self.slot_bits) - 1, 1 << (self.slot_bits - 1), []
        for _ in range(self.slots):
            s = m & mask
            if s >= half:
                s -= 1 << self.slot_bits
            out.append(s)
            m = (m - s) >> self.slot_bits
        return out

    def _unpack_sum(self, m):
        """Decrypted packed integer -> sum of its signed slots."""
        return sum(self.unpack_slots(m))

    def decrypt(self, encrypted_stats):
        res = {}
        for k, (ct, exp) in encrypted_stats.items():
            if exp != 0:
                # A ciphertext multiplied by a float (MeanOp.compute's unused "mean" = sum * 1/n)
                # scales every slot and cannot be unpacked; finalize only uses the sums.
                continue
            res[k] = decode(self._unpack_sum(self._private_key.raw_decrypt(ct)), self.decimals)
        return res

# fixed-point encoding, default to 3 decimal places
def encode(values, decimals=3):
    """float array -> list of python ints (python ints avoid int64 overflow)."""
    scale = 10 ** decimals
    return [int(v) for v in np.rint(np.asarray(values, dtype=float) * scale)]

def encode_center(values, decimals=3):
    scale = 10 ** decimals
    return float(np.mean(values) * scale)

def decode(value, decimals=3):
    """decrypted integer sum -> float"""
    return value / (10 ** decimals)
