![1798211558601](image/README/1798211558601.png)![1798211562019](image/README/1798211562019.png)![1798211566289](image/README/1798211566289.png)# Assessing the Digital Divide across Indonesian Districts and Cities Using Explainable Machine Learning and the Indonesia Digital Society Index

**Authors:** Devi Nirwana, Muhammad Faisal, Desi Anggreani, Titik Khawa Abd Rahman, Rizki Yus![1798211576502](image/README/1798211576502.png)![1798211591769](image/README/1798211591769.png)![1798211606346](image/README/1798211606346.png)![1798211617092](image/README/1798211617092.png)![1798211619270](image/README/1798211619270.png)liana Bakti

**Corresponding author:** Muhammad Faisal

## Repository contents

| Path | Contents |
| --- | --- |
| [Dataset/](Dataset/README.md) | Analytical dataset for 514 districts and cities, 2022–2025, with 38 columns and 62 areas classified as 3T. Includes the tabular input extracts and source inventory. |
| [src/](src/) and [run_pipeline.py](run_pipeline.py) | Dataset integration, inequality analysis, nested validation, Random Forest SHAP, simulations, and spatial analysis. |
| [revision_jnest/](revision_jnest/) | Sensitivity analyses, cross-model attribution comparisons, bootstrap intervals, targeting comparison, audits, and the plotting script for manuscript Figures 7 and 8. |
| [output/](output/) | Reference analysis tables and regenerated figures. These are analysis outputs and use the script filenames. |
| [Supplementary protocol](docs/Supplementary_Data_Cleaning_and_Reconciliation_Protocol.docx) | Region reconciliation, BPS column-label diagnosis, and the record of the 25 merge-code collisions. |

The reference table for Reviewer B5 is [S3](revision_jnest/analysis/table_s3_simulation_uncertainty.csv). It includes the 16.80 percentage-point reduction and its paired 95% confidence interval. The equal-constraint targeting comparison and direct bootstrap contrast for Reviewer B6 are [S4](revision_jnest/analysis/table_s4_targeting_comparison.csv) and [S4b](revision_jnest/analysis/table_s4b_targeting_contrast.csv).

Manuscript Figure 7 is [fig6_shap_summary_L4.png](output/figures/fig6_shap_summary_L4.png) and manuscript Figure 8 is [fig7_shap_dependence_L4.png](output/figures/fig7_shap_dependence_L4.png). For checking manuscript graphics, use the reference analysis outputs here.

| Manuscript item | Reference output |
| --- | --- |
| Figure 9, group-level SHAP attributions | [Plot](output/figures/fig8_shap_group.png) and [underlying table](output/tables/table5_shap_by_group.csv) |
| Figure 10, model-based scenarios | [Plot](output/figures/fig9_policy_simulation.png), [point estimates](output/tables/table6_policy_simulation.csv), and [intervals](revision_jnest/analysis/table_s3_simulation_uncertainty.csv) |
| Figures 11–12, spatial analysis | Generate locally with stage 4 and the GADM input. See the [global Moran table](output/tables/table7_spatial_autocorrelation.csv) and [coordinate-free LISA results](output/tables/table7b_lisa_clusters_public.csv). |

## Reproduce the analyses

Use Python 3.13 from the repository root. The commands below start from the bundled analytical snapshot at `Dataset/Dataset_Analisis_KabKota.csv`, the dataset used for the manuscript. This sequence skips dataset construction and keeps the reference input intact. These instructions replace the original project-specific paths and diagram step listed in the supplementary protocol.

Windows PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_pipeline.py --from 2 --skip-spatial
.\.venv\Scripts\python.exe revision_jnest/reviewer_reanalysis.py --skip-spatial
.\.venv\Scripts\python.exe revision_jnest/render_l4_shap_figures.py
```

macOS or Linux:

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_pipeline.py --from 2 --skip-spatial
.venv/bin/python revision_jnest/reviewer_reanalysis.py --skip-spatial
.venv/bin/python revision_jnest/render_l4_shap_figures.py
```

The scripts write to `output/` and `revision_jnest/analysis/`. Use a separate working copy if you want to keep the reference outputs available for comparison. Figure typography is best reproduced with Times New Roman installed.

### Optional rebuild from the source extracts

In a separate working copy, run `python run_pipeline.py --only 1` to test the data integration. It replaces the analytical CSV in that copy. Small numerical precision differences in some 2025 scores can change estimates from tree models. Use the bundled analytical snapshot when reproducing the reported results.

For the spatial stage, obtain the Indonesia level-2 **GADM 4.1 GeoJSON** and place it at `Dataset/GeoJSON/gadm41_IDN_2.json`. Then run `python run_pipeline.py --only 4` and `python revision_jnest/reviewer_reanalysis.py`. The full reviewer script also reruns the non-spatial analyses. See the [data source and terms](Dataset/README.md) before sharing spatial inputs or outputs.

## Data and Code Availability

Suggested wording for the manuscript once the repository is public:

> The district- and city-level analytical dataset, Python scripts, and reference outputs are available at [public repository URL]. The source inventory and supplementary data-cleaning protocol accompany the repository. The Indonesia level-2 boundaries used for the spatial analysis are available separately from GADM 4.1 under its terms of use.

Cite these materials using the full study title and author list above. Source data retain the terms of their publishers. Publication of the package does not assign an additional license to upstream data.
