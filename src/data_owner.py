"""
data_owner.py
"""
import pandas as pd
import tenseal as ts
import numpy as np
import operations as op
import schema as sch
from backends import encode_center

class DataOwner:
    """
    Class represeting the data owner.

    The encryption scheme is chosen and constructed in the backend
    """
    def __init__(self, data_dict, backend, server_dots=True, send_centers=False):
        self.data_dict = data_dict
        self.backend = backend
        self.server_dots = server_dots
        self.send_centers = send_centers
        self.shared_cols = None # keeps track of shared columns if they need to be precomputed for the colaborator
        if self.server_dots and not backend.supports_server_dots:
            raise ValueError(
                f"{backend.scheme} cannot multiply ciphertexts; "
            )

    def public_context(self):
            return self.backend.public_context()

    def validate(self, query):
        """
        Hook for later policy checks 
        (min group size, query budget, allow-list).
        """
        op.validate_query(query, self.data_dict)

    def package(self, df, query=None):
        """
        Tier 1: query=None encrypts every term. - Only this for now
        Tier 2: only what the query needs.
        """
        if query is None:
            if not self.server_dots:
                raise ValueError(
                    "query=None is only valid when the server computes dot products: "
                    "products cannot be precomputed without seeing the query"
                )
            terms = self.data_dict.all_terms()
        else:
            self.validate(query)
            terms = op.required_terms(query, self.data_dict, self.server_dots)
        self.shared_cols = {term: op.derived_values(df, term) for term in terms}
        encrypted_cols = {term: self.backend.encrypt_column(values) for term, values in self.shared_cols.items()}

        centers = None
        if query.op == "corr" and self.send_centers:
            centers = (
                encode_center(df[query.x].mean()),
                encode_center(df[query.y].mean())
            )
        
        return {"n_rows": len(df), "columns": encrypted_cols, "centers": centers}

    def decrypt(self, encrypted_stats):
        """
        Decrypt the returned values
        """
        return self.backend.decrypt(encrypted_stats)


    def finalize_result(self, result, n):
        """
        result = {"stats": {...ciphertexts}, "recipe": query dict}.
        The query is only ever parsed into a Query and validated against the
        op library
        no collaborator-supplied code is executed.
        """
        q = op.Query.from_dict(result["query"])
        op.validate_query(q, self.data_dict)
        stats = self.decrypt(result["stats"])
        # For each operation, there is a different post-processing step
        rows = op.OPS[q.op].finalize(q, self.data_dict, stats, n, self.server_dots)
        return pd.DataFrame(rows, columns=["query", "target", "group", 'level', 'value'])