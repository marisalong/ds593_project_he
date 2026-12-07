"""
experiments.py

Hold experiments so that they are easy to re-run
"""
import pandas as pd
import operations as op
from schema import DataDictionary, CategoricalColumn, NumericColumn
from backends import CKKSBackend, PaillierBackend

from ingestor import download_and_clean_ascincome
import data_owner as do
import collaborator as colab
from metrics import Measure, package_nbytes

CATEGORY_DOMAINS = {
    "INCOME_BRACKET": [0, 1],          # 0: <= $50k, 1: > $50k
    "SCHL": list(range(0, 25)),        # educational attainment
    "RAC1P": list(range(1, 10)),       # race
    "SEX": [1, 2],                     # sex
    "COW": list(range(0, 10)),         # class of worker
    "MAR": list(range(1, 6)),          # marital status
}
GROUP_VARS = ["INCOME_BRACKET", "SCHL", "RAC1P", "SEX", "COW"]

# Variables for which you want to calculate the mean
MEAN_TARGETS = ["PINCP", "AGEP", "WKHP"]


# TODO: update this with everything that we want to be included in the data dictionary
DATA_DICT = DataDictionary({
    "AGEP": NumericColumn(bounds=(0, 99)),
    "WKHP": NumericColumn(bounds=(0, 99)),
    "PINCP": NumericColumn(bounds=(-20_000, 2_000_000)),
    "INCOME_BRACKET": CategoricalColumn(levels=(0, 1)),
    "SEX": CategoricalColumn(levels=(1, 2)),
    "MAR": CategoricalColumn(levels=(1, 2, 3, 4, 5)),
})

""" Queries """
# Means 
MEANS = {

}
pincp_mean = {"op":"mean", "target":"PINCP"}
pincp_mean_grouped = {"op": "mean", "target": "PINCP", "by": "SEX"}
corr_AGEP_WKHP = {"op": "corr", "x": "AGEP", "y": "WKHP"}
agep_mean = op.Query(op="mean", target="AGEP")
wkhp_mean = op.Query(op="mean", target="WKHP")


""" Experiments """

def run_plaintext(df, q, dd):
    """
    Ground truth on unencrypted data, 
    driven by the same query.
    """
    op.validate_query(q, dd)
    return pd.DataFrame(op.OPS[q.op].plain(q, dd, df), columns=["query", "target", "group", 'level', 'value'])

def setup_fhe(dd):
    """
    Initialization for FHE
    takes in a data dictionary
    """
    backend = CKKSBackend(batched=True)
    server_dots = True
    data_owner = do.DataOwner(dd, backend, server_dots=server_dots)
    public_context = data_owner.public_context()
    collaborator = colab.Collaborator(public_context, dd, 'ckks', server_dots=server_dots)
    return data_owner, collaborator

def setup_fhe_optimized(dd):
    """
    Initialization for FHE optimized version
    which pushes dot products to the client (data owner)
    instead of the server
    """
    backend = CKKSBackend(batched=True)
    server_dots = False
    data_owner = do.DataOwner(dd, backend, server_dots=server_dots)
    public_context = data_owner.public_context()
    collaborator = colab.Collaborator(public_context, dd, 'ckks', server_dots=server_dots)
    return data_owner, collaborator


def setup_paillier(dd):
    backend = PaillierBackend()
    server_dots = False
    data_owner = do.DataOwner(dd, backend, server_dots=server_dots)
    public_context = data_owner.public_context()
    collaborator = colab.Collaborator(public_context, dd, 'paillier', server_dots=server_dots)
    return data_owner, collaborator

def run_encrypted_pipe(df, q, dd, data_owner, collaborator, verbose=False):
    """
    Runs fully homomorphic encryption experiment
    """
    costs = {}
    query_name = q.get_name()
    op.validate_query(q, dd)
    # query = collaborator.make_query(**pincp_mean)
    if verbose:
        print('Query')
        print(q)

    # TODO: We aren't using this yet, since this should check
    # that the query isn't requesting anything that is 
    # restricted
    # data_owner.validate_query()

    # encrypt the query:
    with Measure(f'{query_name}_encryption') as m:
        encrypted_package = data_owner.package(df, q)
    costs.update(m.summary())
    if verbose:
        # TODO: print out the package size here
        print('Encrypted Package')

    # sends to collaborator (right now, running on the same server)
    with Measure(f'{query_name}_computation') as m:
        encrypted_response = collaborator.compute(encrypted_package, q)
    costs.update(m.summary())
    if verbose:
        print('Stats Calculated with FHE')

    # sends back to the data owner for decryption and post-processing
    # (right now, running on the same server)
    # finalize the result by pefroming any finishing operations
    with Measure(f'{query_name}_decrypt_and_finalize') as m:
        result = data_owner.finalize_result(encrypted_response, len(df))
    costs.update(m.summary())

    return costs, result


def test1():
    """
    Simple test to compare mean PINCP
    """
    print('Running Test 1')
    df = download_and_clean_ascincome(states=['MA'], 
                             year=2018, 
                             horizon='1-Year', 
                             features='all', 
                             min_age=18,
                             download=True)
    df_processed = df[["AGEP", "COW", "SCHL", "MAR", "RELP", "WKHP", "SEX", "RAC1P", "PINCP", "PWGTP", "income_over_50k"]]
    # df_processed = pd.get_dummies(df_processed, columns=["COW", "SCHL", "MAR", "RELP", "SEX", "RAC1P"], dtype=int)
    # print(df_processed.head())
    df_processed = df_processed.dropna()
    df_sampled = df_processed.sample(n=1000, random_state=42)

    # test with query for Mean PINCP
    # q = op.Query(op="mean", target="PINCP")
    # q = op.Query(op="mean", target="PINCP", by="SEX")
    q = op.Query(op="corr", x="AGEP", y="WKHP")
    with Measure('plaintext_pipeline') as m:
        features_raw = run_plaintext(df_sampled, q, DATA_DICT)
    print("RAW")
    print(features_raw)
    print(m.summary())

    # initialize the fhe PIPE
    with Measure('Initialize_FHE') as m:
        data_owner, collaborator = setup_fhe(DATA_DICT)
    print(m.summary())

    # test fhe with Mean PINCP
    with Measure('FHE_pipeline') as m:
        query_costs, result = run_encrypted_pipe(df_sampled, q, DATA_DICT, 
                                      data_owner, collaborator, verbose=True)
    print(m.summary())
    print(result)
    print(query_costs)

def test2():
    """
    Simple test to compare mean PINCP
    """
    print('Running Test 2')
    df = download_and_clean_ascincome(states=['MA'], 
                             year=2018, 
                             horizon='1-Year', 
                             features='all', 
                             min_age=18,
                             download=True)
    df_processed = df[["AGEP", "COW", "SCHL", "MAR", "RELP", "WKHP", "SEX", "RAC1P", "PINCP", "PWGTP", "income_over_50k"]]
    df_processed = pd.get_dummies(df_processed, columns=["COW", "SCHL", "MAR", "RELP", "SEX", "RAC1P"], dtype=int)
    # print(df_processed.head())
    df_processed = df_processed.dropna()
    df_sampled = df_processed.sample(n=1000, random_state=42)

    # test with query for Mean PINCP
    # q = op.Query(op="mean", target="PINCP")
    # q = op.Query(op="mean", target="PINCP", by="SEX")
    q = op.Query(op="corr", x="AGEP", y="WKHP")
    with Measure('plaintext_pipeline') as m:
        features_raw = run_plaintext(df_sampled, q, DATA_DICT)
    print("RAW")
    print(features_raw)
    print(m.summary())

    # initialize the fhe PIPE
    with Measure('Initialize_FHE') as m:
        data_owner, collaborator = setup_fhe_optimized(DATA_DICT)
    print(m.summary())

    # test fhe with Mean PINCP
    with Measure('FHE_pipeline') as m:
        query_costs, result = run_encrypted_pipe(df_sampled, q, DATA_DICT, 
                                      data_owner, collaborator, verbose=True)
    print(m.summary())
    print(result)
    print(query_costs)

def test3():
    """
    Simple test to compare mean PINCP
    """
    print('Running Test 3')
    df = download_and_clean_ascincome(states=['MA'], 
                             year=2018, 
                             horizon='1-Year', 
                             features='all', 
                             min_age=18,
                             download=True)
    df_processed = df[["AGEP", "COW", "SCHL", "MAR", "RELP", "WKHP", "SEX", "RAC1P", "PINCP", "PWGTP", "income_over_50k"]]
    df_processed = pd.get_dummies(df_processed, columns=["COW", "SCHL", "MAR", "RELP", "SEX", "RAC1P"], dtype=int)
    # print(df_processed.head())
    df_processed = df_processed.dropna()
    df_sampled = df_processed.sample(n=1000, random_state=42)

    # test with query for Mean PINCP
    # q = op.Query(op="mean", target="PINCP")
    # q = op.Query(op="mean", target="PINCP", by="SEX")
    q = op.Query(op="corr", x="AGEP", y="WKHP")

    with Measure('plaintext_pipeline') as m:
        features_raw = run_plaintext(df_sampled, q, DATA_DICT)
    print("RAW")
    print(features_raw)
    print(m.summary())

    # initialize the fhe PIPE
    with Measure('Initialize_Pallier') as m:
        data_owner, collaborator = setup_paillier(DATA_DICT)
    print(m.summary())

    # test fhe with Mean PINCP
    with Measure('HE_pipeline') as m:
        query_costs, result = run_encrypted_pipe(df_sampled, q, DATA_DICT, 
                                      data_owner, collaborator, verbose=True)
    print(m.summary())
    print(result)
    print(query_costs)

if __name__ == "__main__":
    test1()
    test2()
    test3()


