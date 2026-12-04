"""
data_owner.py
"""
import numpy as np
import pandas as pd
import tenseal as ts

import operations as op
import schema as sch


# TODO: move somewhere else? to ingestor?
def validate_prepared(df, category_domains, target):
    """
    This method ensures that the dataframe has been adequately
    preprocessed for the HE pipeline
    """
    for category in category_domains:
        if category not in df.columns:
            raise IndexError(f'{category} not found in the dataframe columns.')
    if target not in df.columns:
        raise IndexError(f'{category} not found in the dataframe columns.')
    if df.isna().values.any():
        raise ValueError('dataframe contains nan values')
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in df.dtypes):
        raise TypeError(f'dataframe contains non-numeric values.')
    out = df[category_domains + [target]].copy()
    return out.reset_index(drop=True)

class DataOwner:
    """
    Class represeting the data owner.

    """
    def __init__(self, data_dict, poly_modulus_degree=8192, coeff_mod_bit_sizes=(60, 40, 40, 60),
                 global_scale=2 ** 40):
        self.data_dict = data_dict
        self.context = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=poly_modulus_degree,
            coeff_mod_bit_sizes=list(coeff_mod_bit_sizes),
        )
        self.context.global_scale = global_scale
        self.context.generate_galois_keys() # for rotations
        self.slots = poly_modulus_degree // 2

    def public_context(self):
        return self.context.serialize(save_secret_key=False)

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
        terms = self.data_dict.all_terms() if query is None else op.required_terms(query, self.data_dict)
        n = len(df)
        columns = {}
        for term in terms:
            values = sch.term_values(df, term)
            # Zero-pad to a multiple of `slots` so every chunk has the same size:
            # the collaborator adds chunks element-wise, which fails on a shorter
            # last chunk (n > slots). Zeros don't change sums or dot products.
            values = np.pad(values, (0, -n % self.slots))
            columns[term] = [
                ts.ckks_vector(self.context, values[i:i + self.slots].tolist()).serialize()
                for i in range(0, n, self.slots)
            ]
        return {"n_rows": n, "columns": columns}

    def decrypt(self, encrypted_stats):
        """
        Decrypt the returned values
        """
        # stats = encrypted_stats['stats']
        return {k: ts.ckks_vector_from(self.context, b).decrypt()[0]
                for k, b in encrypted_stats.items()}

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
        # For each operation, there is a different "finalize" step that performs any post-processing.
        return pd.DataFrame(op.OPS[q.op].finalize(q, self.data_dict, stats, n), columns=["query", "target", "group", 'level', 'value'])