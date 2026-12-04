# Best Matching Identification Needs Only Alternating Cycles

Code and Technical Appendix for the AAAI 2027 paper:

**Best Matching Identification Needs Only Alternating Cycles: Exact Information Complexity and Certified Sampling**  
Minje Kim, Keeheon Lee\*, Chi-Guhn Lee\*  
(\*Corresponding authors)

- **Technical Appendix:** [`appendix.pdf`](appendix.pdf)

## Repository Layout

- `appendix.pdf`: Standalone Technical Appendix with complete proofs, complexity reductions, certified stopping analyses, and extended benchmarks.
- `code/`: CSTS, ACTS, baseline implementations, synthetic benchmarks, and Figure 1 generator (`fig1_conceptual.py`).
- `code/certified/`: Graph-support time-uniform stopping certificate, polynomial ratio-cycle LP certificate (`poly_support.py`), tangent lower certificate (`tangent_certificate.py`), $O(n)$ cheapest-cycle refinement (`cycle_sharpening.py`), and matched-protocol runners (`direct_support_benchmark.py`, `combgame_reference.py`, `dense_online.py`, `validate_dense_online.py`).
- `derived_instances/`: Hash-verified benchmark arrays (`.npz` and `manifest.json`) for seed-level reproduction.

## Setup

Tested with Python 3.12.13, NumPy 2.2.6, and SciPy 1.17.1:

```bash
pip install -r requirements.txt
```

## Quick Reproduction

```bash
# Synthetic scaling and exact information-game verification
python code/run_v3.py

# Matched-protocol certified and practical comparisons on derived_instances/
python code/certified/direct_support_benchmark.py
python code/certified/combgame_reference.py

# Enumeration-free polynomial ratio-cycle LP on unpruned K_{n,n} (n = 20, 40, 80)
python code/certified/dense_online.py
python code/certified/validate_dense_online.py
```

## Citation

```bibtex
@inproceedings{kim2027bestmatching,
  title     = {Best Matching Identification Needs Only Alternating Cycles: Exact Information Complexity and Certified Sampling},
  author    = {Kim, Minje and Lee, Keeheon and Lee, Chi-Guhn},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

## License

Code is released under the [MIT License](LICENSE). `appendix.pdf` is released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
