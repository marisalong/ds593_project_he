"""
data_owner.py
"""
import pandas as pd
import tenseal as ts

import operations as op
import schema as sch

class DataOwner:
    """
    Class represeting the data owner.

    The encryption scheme is chosen and constructed in the backend
    """
    def __init__(self, data_dict, backend, server_dots=True):
        self.data_dict = data_dict
        self.backend = backend
        self.server_dots = server_dots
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
        print('QUERY')
        print(query)
        input()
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
            if not self.server_dots:
                pass
            print(f'SEVER DOTS IS {self.server_dots}')
            print('TERMS')
            print(terms)
            input()
        self.shared_cols = {term: op.derived_values(df, term) for term in terms}
        encrypted_cols = {term: self.backend.encrypt_column(values) for term, values in self.shared_cols.items()}

        return {"n_rows": len(df), "columns": encrypted_cols}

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
        # TODO: implement validate terms to make sure that we got
        # back from as the query something consistent with what we shared
        # with the 
        # print('query returned from collaborator')
        # print(q)
        # input()
        op.validate_query(q, self.data_dict)
        stats = self.decrypt(result["stats"])
        print('STATS')
        print(stats)
        input()
        # For each operation, there is a different "finalize" step that performs any post-processing.
        rows = op.OPS[q.op].finalize(q, self.data_dict, stats, n, self.server_dots)
        return pd.DataFrame(rows, columns=["query", "target", "group", 'level', 'value'])