"""
collaborator.py

Holds Collaborator class and related methods
"""
import json
import tenseal as ts
import operations as op
from phe import paillier


class Collaborator:
    """
    Class defining the collaborator, 
    who will run a query on homomorphically encrypted data
    """
    def __init__(self, public_context, data_dict, backend_type, server_dots=True):
        self.backend_type = backend_type
        self.context = self.load_public_context(public_context)
        self.data_dict = data_dict
        self.server_dots = server_dots
        if server_dots and self.backend_type != "ckks":
            raise ValueError(
                f"{self.backend_type} cannot multiply ciphertexts; "
            )
        
    def load_public_context(self, public_context):
        """Load public context (for the collaborator)"""
        if self.backend_type == "paillier":
            context = paillier.PaillierPublicKey(int(json.loads(public_context)["n"]))
            if not isinstance(context, paillier.PaillierPublicKey):
                raise ValueError("research must load only the public context")
        elif self.backend_type == "ckks":
            context = ts.context_from(public_context)
            if context.has_secret_key():
                raise ValueError("researcher must not hold the secret key")
        else:
            raise TypeError('Backend not supported')
        return context

    def load_columns(self, package, needed):
        """
        Loads columns correctly for ckks or paillier
        """
        def paillier_load(public_key, ct_tuple):
            """Helper function for paillier"""
            return paillier.EncryptedNumber(public_key, ct_tuple[0], ct_tuple[1])
        if self.backend_type == "paillier":
            return { t: [paillier_load(self.context, b) for b in package["columns"][t]]
                    for t in needed}
        return {t: [ts.ckks_vector_from(self.context, b) for b in package["columns"][t]]
                for t in needed}

    def encrypted_sum(self, cols, t):
        """
        Calculate encrypted sum for CKKS or Paillier
        """
        if self.backend_type == "paillier":
            enc = self._sum(cols[t])
            return (enc.ciphertext(), enc.exponent)
        else:
            return self._sum(cols[t]).serialize()


    def make_query(self, **spec):
        q = op.Query(**spec)
        op.validate_query(q, self.data_dict)
        return q

    def _sum(self, chunks):
        total = chunks[0]
        for chunk in chunks[1:]:
            total = total + chunk
        return total.sum() if self.backend_type == "ckks" else total

    # TODO: figure out how to document that this shouldn't be available 
    # for the simply adata_dictitive HE
    @staticmethod
    def _dot(a_chunks, b_chunks):
        total = a_chunks[0].dot(b_chunks[0])
        for a, b in zip(a_chunks[1:], b_chunks[1:]):
            total += a.dot(b)
        return total

    def compute(self, package, query):
        """
        Compute the sum and dot products
        Returns a dictionary with 
        stats holding the sums and dot products
        query holding the query"""
        op.validate_query(query, self.data_dict)
        sums, dots = op.OPS[query.op].requests(query, self.data_dict, self.server_dots)
        needed = list(dict.fromkeys(sums + [t for pair in dots for t in pair]))
        missing = [t for t in needed if t not in package["columns"]]
        if missing:
            raise KeyError(f"package is missing terms required by the query: {missing}")
        cols = self.load_columns(package, needed)
        stats = {}
        for t in sums:
            stats[f"sum[{t}]"] = self.encrypted_sum(cols, t)
        # dots will be [] if server_dots is False 
        for a, b in dots:
            stats[f"dot[{a},{b}]"] = self._dot(cols[a], cols[b]).serialize()
        return {"stats": stats, "query": query.to_dict()}