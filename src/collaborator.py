"""
collaborator.py

Holds Collaborator class and related methods
"""
import tenseal as ts
import operations as op


class Collaborator:
    """
    Class defining the collaborator, 
    who will run a query on homomorphically encrypted data
    """
    def __init__(self, public_context, data_dict):
        self.context = ts.context_from(public_context)
        assert not self.context.has_secret_key(), "researcher must not hold the secret key"
        self.data_dict = data_dict

    # def _load(self, package):
    #     return {
    #         name: [ts.ckks_vector_from(self.context, blob) for blob in chunks]
    #         for name, chunks in package["columns"].items()
        # }
    def make_query(self, **spec):
        q = op.Query(**spec)
        op.validate_query(q, self.data_dict)
        return q

    @staticmethod
    def _sum(chunks):
        total = chunks[0]
        for chunk in chunks[1:]:
            total = total + chunk
        return total.sum()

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
        sums, dots = op.OPS[query.op].requests(query, self.data_dict)
        needed = op.required_terms(query, self.data_dict)
        missing = [t for t in needed if t not in package["columns"]]
        if missing:
            raise KeyError(f"package is missing terms required by the query: {missing}")
        cols = {t: [ts.ckks_vector_from(self.context, b) for b in package["columns"][t]]
                for t in needed}
        stats = {}
        for t in sums:
            stats[f"sum[{t}]"] = self._sum(cols[t]).serialize()
        for a, b in dots:
            stats[f"dot[{a},{b}]"] = self._dot(cols[a], cols[b]).serialize()
        return {"stats": stats, "query": query.to_dict()}
