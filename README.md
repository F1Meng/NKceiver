# NKceiver

NKceiver predicts disease class, COVID-19 severity and ICI response from single-cell NK-cell expression profiles and reports state-level contributions to each prediction.

## Installation

Python 3.11.

```bash
git clone https://github.com/F1Meng/NKceiver.git
cd NKceiver
python3.11 -m pip install -r requirements.txt .
```

Normally, this installation takes about 10 to 20 minutes.

## Model weights

Download the shared annotator and selected task bundle from [NKceiver](https://huggingface.co/F1Meng/NKceiver):

```text
resources/NKceiver/weights/
├── annotator.pt
└── <task>/
    ├── bundle.json
    └── model.ckpt
```

The task is `disease`, `covid` or `ici`.

## Demo

Synthetic disease classification example: [GitHub Releases](https://github.com/F1Meng/NKceiver/releases).

```bash
unzip nkceiver-disease-demo-v1.0.0.zip
nkceiver-predict --input nkceiver-disease-demo/synthetic_donor.h5ad \
  --bundle nkceiver-disease-demo/weights --task disease --counts-key X \
  --sample-key sample_id --patient-key donor_id --output results/demo
```

The demo takes approximately 1–2 minutes on the tested system.

Results are saved to `results/demo/`: `prediction.csv` contains class probabilities and the predicted class, `states.csv` contains NK-state contributions, and `report.md` summarizes the results.

## Usage

Provide an H5AD file containing one donor's NK cells:

- Raw counts in `X` or a named layer.
- Unique gene symbols in `var_names`, covering all genes in the selected `bundle.json`.
- Unique cell identifiers and nonzero counts on the model gene panel for each cell.
- For multiple samples, `sample_id` and `donor_id` columns in `obs`.

```bash
nkceiver-predict --input donor_NK.h5ad --bundle resources/NKceiver/weights \
  --task disease --counts-key X --output results/donor
```

For multiple samples, add `--sample-key sample_id --patient-key donor_id`.

## Citation

> Meng, F., Lin, P., Zhang, S., Li, T., Liu, Z., Ye, P., Zhong, C. & Zhou, Y. **Disease-associated NK-cell state remodeling reveals transcriptional profiles predictive of clinical phenotypes.** *bioRxiv* (2026). [doi:10.64898/2026.10.22.760478](https://doi.org/10.64898/2026.10.22.760478).

<details>
<summary>BibTeX</summary>

```bibtex
@article{meng2026hnka,
  author = {Meng, Fanyi and Lin, Peiran and Zhang, Shunjie and Li, Tianhao and Liu, Zili and Ye, Peng and Zhong, Chao and Zhou, Yuan},
  title = {Disease-associated {NK}-cell state remodeling reveals transcriptional profiles predictive of clinical phenotypes},
  journal = {bioRxiv},
  year = {2026},
  doi = {10.64898/2026.10.22.760478},
  url = {https://doi.org/10.64898/2026.10.22.760478}
}
```

</details>

## License

[MIT](LICENSE).
