"""
backends.py

    scheme                  short name, e.g. "ckks"
    supports_server_dots    True if the server can multiply two ciphertexts
    public_context()        bytes the collaborator needs (no secret key)
    encrypt_column(values)  np.ndarray of floats -> list of serialisable ciphertexts
    decrypt(enc_stats)      {key: serialised ciphertext} -> {key: float}
"""
import json

import numpy as np
import tenseal as ts
from phe import paillier, util

# import encoding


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
        # if self.batched:
        return {k: ts.ckks_vector_from(self.context, b).decrypt()[0]
                for k, b in encrypted_stats.items()}
        # return { k: [
        #         ts.ckks_vector_from(self.context, b).decrypt()[0]
        #         for b in ciphertexts
        #     ] for k, ciphertexts in encrypted_stats.items()}


## TODO: add implementation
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

# fixed-point encoding, default to 3 decimal places
def encode(values, decimals=3):
    """float array -> list of python ints (python ints avoid int64 overflow)."""
    scale = 10 ** decimals
    return [int(v) for v in np.rint(np.asarray(values, dtype=float) * scale)]


def decode(value, decimals=3):
    """decrypted integer sum -> float"""
    return value / (10 ** decimals)
