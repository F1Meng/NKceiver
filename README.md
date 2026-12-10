# NKceiver

NKceiver predicts disease class, COVID-19 severity and ICI response from single-cell NK-cell expression profiles and reports state-level contributions to each prediction.

## Installation

Python 3.11.

No specific non-standard hardware is required.

```bash
git clone https://github.com/F1Meng/NKceiver.git
cd NKceiver
python3.11 -m pip install -r requirements.txt .
```

Normally, this installation takes about 10 to 20 minutes.

## Model weights

Request access on the [NKceiver resource page](https://huggingface.co/F1Meng/NKceiver), then download the shared annotator and selected task bundle:

```text
resources/NKceiver/weights/
├── annotator.pt
└── <task>/
    ├── bundle.json
    └── model.ckpt
```

The task is `disease`, `covid` or `ici`.

## Demo

Disease classification using 2,562 NK cells from ten donors across ten classes in the Unseen patients cohort.

Download [nkceiver-disease-demo.zip](https://github.com/F1Meng/NKceiver/releases/tag/demo-disease-v2) from the release's **Assets** into the repository directory.

```bash
unzip nkceiver-disease-demo.zip
nkceiver-predict --input nkceiver-disease-demo/donors.h5ad \
  --bundle nkceiver-disease-demo/weights --task disease --counts-key X \
  --sample-key sample_id --patient-key donor_id --output results/demo
```

The demo takes approximately 1–2 minutes on the tested system.

Results are saved to `results/demo/`: `predictions.csv` contains one row per donor with class probabilities (`P::<class>`) and the predicted class; `state_contributions.csv` contains the signed Integrated Gradients contribution of each `nk_state` to the target class. Reference disease labels are stored in `donors.h5ad` under `obs["disease_condition"]`.

## Usage

Provide an H5AD file with raw NK-cell counts in `X` or a named layer, gene symbols in `var_names`, and sample/donor identifiers in `obs`.

```bash
nkceiver-predict --input donor_NK.h5ad --bundle resources/NKceiver/weights \
  --task disease --counts-key X --output results/donor
```

Use `--sample-key sample_id` for sample-level results. Adding `--patient-key donor_id` outputs donor-level probabilities and contributions, averaged equally across usable samples.

Disease contributions target the predicted class; COVID-19 and ICI contributions target `severe_or_critical` and `responder`, respectively.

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
