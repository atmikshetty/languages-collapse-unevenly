# Languages Collapse Unevenly

We compared multilingual models trained on the previous generation’s output with
models trained on fresh web text. For each language variety, we measured the gap
in prediction loss on the 100 least typical of 1,000 held-out documents.

Over five generations, the gap in bits per byte grew **2.0–2.3 times as fast**
for Swahili and romanized Hindi as for English in Apertus-0.5B, and **4.2–5.7
times as fast** in Apertus-1.5B. For Hindi in Devanagari and for Bengali, the
95% confidence intervals for these ratios included 1 at both model sizes.

[Read the paper on Zenodo](https://doi.org/10.5281/zenodo.24517241) · [Browse the results](results/README.md)

## Reproduce the results

From the repository root, use Python 3.12 and Make. The analysis runs on CPU
using the included results, so you can reproduce it without training a model.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt

make test       # Run the tests, including reproduction checks
make numbers    # Rebuild the analyses in results/derived/ and results/numbers/
make figures    # Generate PDF and PNG figures in figures/
```

For byte-identical figures, install Times New Roman. Without it, the tests skip
the figure comparison.

## Repository guide

- [`src/`](src/) contains the training, sampling and evaluation code.
- [`analysis/`](analysis/) computes the estimates and confidence intervals.
- [`figures/`](figures/) contains the plotting scripts and their outputs.
- [`results/`](results/README.md) documents the per-document measurements, audits and summary statistics.
- [`configs/`](configs/README.md) lists the model settings and training conditions.
- [`scripts/`](scripts/) contains the data preparation and audit scripts.
- [`tests/`](tests/) checks the experiment code, headline estimates and reproducibility.

## Citation

```bibtex
@misc{shetty2026languages,
  author    = {Shetty, Atmik},
  title     = {Languages Collapse Unevenly: Multilingual Model Collapse under Recursive Training on Synthetic Text},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24517241},
  url       = {https://doi.org/10.5281/zenodo.24517241}
}
```

## License

The code uses the [MIT License](LICENSE). The results and figures use
[CC BY 4.0](LICENSE-DATA), except for the [Qwen2.5-3B files from Addenda J and K](results/README.md).
The [Qwen Research License](LICENSE-QWEN) limits those files to non-commercial research and evaluation.
