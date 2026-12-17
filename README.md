# SECRT: Statistical Encrypted Computation for Research Teams

This repo captures our prototype of SECRT, which was developed as a semester project for Boston University's DS 593: Privacy Concious Systems. The goal of SECRT is to increase the collaborative capacity of research teams by providing a framework that gives data owners predictiable and repeatable pre- and post-processing tasks, while outsourcing computation to the collaborator. 

## How it works

(#todo: insert the image of our pipeline)

1. **Recieve Query:** The collaborator defines a query from the list of accepted operations.
2. **Initialize Backend:** Based on the operations required by the query and any memory constraint, the data owner initializes the backend with Paillier or CKKS and shares the public context with the collaborator.
3. **Package:** the owner encrypts the terms the collaborator may need and sends the ciphertexts, term count, and optionally the centers (means).
4. **Compute:** the collaborator evaluates sums and dot products under encryption and returns encrypted sufficient statistics along with the query spec.
5. **Finalize:** the owner decrypts and does the plaintext post-processing (division, square root, rounding), returning a results table.

The owner only ever runs its own copy of the shared operation library, so no collaborator-supplied code is executed.

### Key concepts

- **Terms:** the unit of encryption. They can be numeric columns, categorical levels, or products, if the data owner pre-computes dot products.
- **Data dictionary:** public metadata (column names, levels, numeric bounds) shared by both parties.
- **Operations:** each op (`mean`, `count`, `corr`) is split into an encrypted stage (`compute`) and a plaintext stage (`finalize`), plus a plaintext reference (`plain`) that we used as a baseline in testing.

## Supported backends

We explored 4 variants (2 for CKKS, 2 for Paillier). Our backend class is set up to be able to flexibly change parameters such as `server_dots` and CKKS or Paillier-specific parameters.

| Name | Scheme | Server multiplies ciphertexts? | Notes |
|---|---|---|---|
| A | CKKS | Yes | Approximate arithmetic |
| B | CKKS, precomputed products | No | Data owner precomputes product terms |
| C | Paillier | No | One ciphertext per row per term |
| D | Paillier + vector packing | No | Many fixed-point values per ciphertext |

## Supported queries

| Query | Description |
|---|---|
| `mean` | Mean of a numeric target, optionally grouped by a categorical column |
| `count` | Row count, optionally grouped by a categorical column |
| `corr` | Pearson correlation of two terms |

## Repository layout

All code needed to replicate our experiments or to write your own can be found in `src/`
| File | Purpose |
|---|---|
| `schema.py` | Data dictionary, column types, term parsing and validation (currently headed `terms.py`; align the name) |
| `operations.py` | `Query` spec and the op library (`MeanOp`, `CountOp`, `CorrOp`) |
| `backends.py` | `CKKSBackend`, `PaillierBackend`, fixed-point encoding |
| `data_owner.py` | `DataOwner`: packaging, decryption, finalization |
| `collaborator.py` | `Collaborator`: encrypted computation |
| `benchmark.py` | Benchmarking code |
| `experiments.py` | Experiments defined specifically for debugging during development |
| `ingestor.py` | Ingestion and cleaning for the ASCIncome dataset |
| `experiments.py` | Experiments defined specifically for debugging during development |
| `metrics.py` | Class used to wrap sections of the code to measure latency and memory |
| `lr_experiment.py` | Logisitc Regression experiment, needs further iteration  |

## Installation

This code was developed using python version 3.14.9.
Please use this version of python to run the code or adjust the requirements.txt file to match your python version.

Run the following command to download the repo and install the required packages:

```bash
git clone https://github.com/marisalong/ds593_project_he.git
cd ds593_project_he
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install gmpy2
```

## Dataset

We used the ASCIncome dataset to evaluate our framework, which can be found here:
- [ASC Income Dataset](https://fairlearn.org/main/user_guide/datasets/acs_income.html)


## Example

To run a simple example using the experiment helper methods from experiments.py, please see the following code snippet:

```python
import experiments as ex
from ingestor import download_and_clean_ascincome

# Load a sample of the ACS income data
df = download_and_clean_ascincome(states=["MA"], year=2018, horizon="1-Year",
                                  features="all", min_age=18, download=True)
df = df[["AGEP", "SEX", "PINCP"]].dropna().sample(n=5000, random_state=42)

# Set up the data owner and collaborator (CKKS, server computes dot products)
owner, collaborator = ex.setup_fhe(
    ex.DATA_DICT,
    poly_modulus_degree=8192,
    coeff_mod_bit_sizes=(60, 40, 40, 60),
)

# Collaborator builds a query from the public data dictionary
query = collaborator.make_query(op="mean", target="PINCP", by="SEX")

# Data Owner encrypts only what the query needs and sends the package
package = owner.package(df, query)

# Collaborator computes on ciphertexts and returns encrypted statistics
response = collaborator.compute(package, query)

# Owner decrypts and finalizes the result
print(owner.finalize_result(response, n=len(df)))

# Compare with the plaintext ground truth
print(ex.run_plaintext(df, query, ex.DATA_DICT))
```


## Evaluation

To run the evaluation please run the following command:

```bash

```

## Limitations

- Closed set of operations (no custom queries supported)
- No verification that returned ciphertexts match the declared query, and no check that decrypted values are aggregates, making it not secure against a malicious collaborator.
- No release policy (minimum group size, query budget) and no differential privacy yet.
- CKKS is approximate; Paillier uses fixed-point precision (6 decimals) and needs value and row bounds for packing.
- Paillier cannot multiply ciphertexts, so correlation needs owner-side precomputation or needs centers to be sent.

## Future work

To extend the work done in this project, there are three avenues we recommend.

1. To protect against output and package privacy, we recommend implementing phase two of SECRT, which uses differential privacy (DP) to mask exact results from each collaborator query. Implementing DP would also include setting performing a sensitivity analysis for each query, which would then be deducted from that collaborator’s privacy budget for the requested columns. This would reduce re-indentification risk associated with reconstruction attacks.

2. Our current system does not allow for much collaborator flexibility with the queries they run, which is limiting in an exploratory research environment. To increase flexibility, we recommend creating computation units that can be combined to compose a query. These units would still inform the data owner of the multiplicative depth and post-processing required to perform a composed query.

3. A final extension would be to create a query evaluation system that collaborators could use to estimate the runtime and check the feasibility of custom queries. 


## License
This project uses:
- [TenSEAL](https://github.com/OpenMined/TenSEAL) (licensed under Apache 2.0) for homomorphic encryption operations on tensors.
- [python-paillier](https://github.com/data61/python-paillier) (`phe`), developed by CSIRO's Data61 and licensed under GPLv3.


## AI Usage Statement
Due to the short timeline for this project, we used Claude to assist with the implementation of this project. Please see the table below for a record of our chats and reasons for each.
| Chat Summary | Reason | Link |
|--|--|--|
| Adjusting the implementation of Op classes to be flexible for different experiments | Iterating more quickly on an idea | https://claude.ai/share/7c55b8b1-0e78-4315-bea4-abbb5f0f4804 |
| Code refactor to split code by responsibility | Cleaning existing code quickly | https://claude.ai/share/d9c256bb-1f5e-4808-bccb-3dcce95e5778 |

