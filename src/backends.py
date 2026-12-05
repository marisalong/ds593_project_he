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

# import encoding


class CKKSBackend:
    scheme = "ckks"
    supports_server_dots = True

    def __init__(self, poly_modulus_degree=8192, coeff_mod_bit_sizes=(60, 40, 40, 60),
                 global_scale=2 ** 40):
        self.context = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=poly_modulus_degree,
            coeff_mod_bit_sizes=list(coeff_mod_bit_sizes),
        )
        self.context.global_scale = global_scale
        self.context.generate_galois_keys()  # for rotations
        self.slots = poly_modulus_degree // 2

    def public_context(self):
        return self.context.serialize(save_secret_key=False)

    def encrypt_column(self, values):
        """One packed ciphertext per `slots` rows."""
        return [
            ts.ckks_vector(self.context, values[i:i + self.slots].tolist()).serialize()
            for i in range(0, len(values), self.slots)
        ]

    def decrypt(self, encrypted_stats):
        return {k: ts.ckks_vector_from(self.context, b).decrypt()[0]
                for k, b in encrypted_stats.items()}


## TODO: add implementation
# class PaillierBackend:

