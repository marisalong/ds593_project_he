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
    
    def paillier_load(self, public_key, ct_tuple):
        """Helper function for paillier"""
        return paillier.EncryptedNumber(public_key, ct_tuple[0], ct_tuple[1])
    
    def load_columns(self, package, needed):
        """
        Loads columns correctly for ckks or paillier
        """
        if self.backend_type == "paillier":
            return { t: [self.paillier_load(self.context, b) for b in package["columns"][t]]
                    for t in needed}
        return {t: [ts.ckks_vector_from(self.context, b) for b in package["columns"][t]]
                for t in needed}

    def encrypted_sum(self, cols, t=None, debug=False):
        """
        Calculate encrypted sum for CKKS or Paillier
        Accepts either a dictionary of columns or encrypted chunks.
        """
        chunks = cols[t] if t is not None else cols
        if self.backend_type == "paillier":
            enc = self._sum_paillier(chunks, debug)
            # print(enc)
            # input()
            # return (enc.ciphertext(), enc.exponent)
        elif self.backend_type == "ckks":
            enc = self._sum_ckks(chunks)
        return enc


    def make_query(self, **spec):
        q = op.Query(**spec)
        op.validate_query(q, self.data_dict, self.server_dots)
        return q

    def _sum_paillier(self, chunks, debug=False):
        """Sum encrypted vectors
        handles Paillier
        """
        def vectorize(item):
            """helper function to vectorize bytes"""
            if isinstance(item, (bytes, bytearray)):
                return self.paillier_load(self.context, item)
            elif debug:
                print('ITEM TYPE')
                print(type(item))
                input()
            return item
        vectors = []
        for chunk in chunks:
            if isinstance(chunk, list):
                for item in chunk:
                    vectors.append(vectorize(item))
            else:
                vectors.append(vectorize(chunk))
        total = vectors[0]
        for chunk in vectors[1:]:
            total += chunk
        return total

    def _sum_ckks(self, chunks):
        """
        Sum encrypted vectors
        can handle ckks, ckks unbatched
        """
        def vectorize(item):
            """helper function to vectorize bytes"""
            if isinstance(item, (bytes, bytearray)):
                return ts.ckks_vector_from(self.context, bytes(item))
            return item
        vectors = []
        for chunk in chunks:
            if isinstance(chunk, list):
                for item in chunk:
                    vectors.append(vectorize(item))
            else:
                vectors.append(vectorize(chunk))
        print('VECTORS')
        print(type(vectors[0]))
        input()
        total = vectors[0].copy()
        for chunk in vectors[1:]:
            total += chunk
        return total.sum()

    # only available with FHE
    @staticmethod
    def _dot(a_chunks, b_chunks):
        total = a_chunks[0].dot(b_chunks[0]).copy()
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
        sums, dots, sum_dots = op.OPS[query.op].requests(query, self.data_dict)
        needed = op.required_terms(query, self.data_dict, self.server_dots)
        missing = [t for t in needed if t not in package["columns"]]
        if missing:
            raise KeyError(f"package is missing terms required by the query: {missing}")
        cols = self.load_columns(package, needed)
        stats = {}
        # original sums to computeencrypted_sum
        for t in sums:
            print("T")
            print(t)
            input()
            stats[f"sum[{t}]"] = self.encrypted_sum(cols, t)
        # compute dot products on server
        if self.server_dots is True:
            for a, b in dots:
                stats[f"dot[{a},{b}]"] = self._dot(cols[a], cols[b])
        # use precomputed dot products
        else:
            for a, b in dots:
                print(f'DOT {a} {b}')
                # stats[f"dot[{a},{b}]"] = package["columns"][f"{a}*{b}"]
                stats[f"dot[{a},{b}]"] = self.encrypted_sum(cols, f"{a}*{b}")
        for a, b in sum_dots:
            # if self.server_dots:
            stats[f"sum[{a}*{b}]"] = stats[f"dot[{a},{b}]"]
            # else:
            #     stats[f"sum[{a}*{b}]"] = self.encrypted_sum([stats[f"dot[{a},{b}]"]])
        print('STATS KEYS')
        print(stats.keys())
        input()
        query_stats = op.OPS[query.op].compute(query, self.data_dict, stats, package["n_rows"],
                                               self.backend_type, self.server_dots)
        return {"stats": query_stats, "query": query.to_dict()}