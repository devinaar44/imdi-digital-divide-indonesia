# Dataset provenance

The analytical CSV contains 514 rows and 38 columns. It combines 2022–2025 IMDI scores and pillars, Statistics Indonesia aggregate indicators, and the 2020–2024 3T classification. The data dictionary is [table0_data_dictionary.csv](../output/tables/table0_data_dictionary.csv).

| Input in this directory | Source and preparation |
| --- | --- |
| `Data Indeks Masyarakat Digital Indonesia Kab_Kota 2022.xlsx` through `2025.xlsx` | Annual district/city extracts from the project copies. These snapshots retain the ten columns and two header rows read by the analysis. The remaining workbook content was excluded. Source: [Komdigi IMDI catalogue](https://imdi.sdmdigital.id/unduh-data), [Satu Data Indonesia IMDI entry](https://data.go.id/dataset/dataset/indeks-masyarakat-digital-indonesia-imdi), and [Komdigi open-data portal policy](https://data.komdigi.go.id/opendata/about). |
| `BPS_IPM_2024_KabKota.csv`, `BPS_RLS_KabKota.csv`, `BPS_Kemiskinan_KabKota.csv`, and `BPS_Pengeluaran_KabKota.csv` | Project extracts of publicly available aggregate indicators from [Statistics Indonesia](https://www.bps.go.id/) under the [BPS website terms](https://www.bps.go.id/id/term-of-use). Consult the protocol and dataset dictionary for reference years and variable names. |
| `BPS_HLS_KabKota.csv` | The original project filename and column name are kept so the existing workflow can read it. The workflow uses this field as 2024 life expectancy at birth. Pacitan and Madiun were checked against [BPS table 414](https://www.bps.go.id/en/statistics-table/2/NDE0IzI%3D/-new-method--life-expectancy-at-birth.html). The original export metadata and full row-level verification are pending. |
| `BPS_Bappenas_Daerah_3T.csv` | The project’s reconciled 62-regency list, based on the annex to [Presidential Regulation No. 63 of 2020](https://peraturan.bpk.go.id/Details/136563/perpres-no-63-tahun-2020). |
| `Dataset_Analisis_KabKota.csv` | Verified analytical snapshot combining the preceding inputs. Rebuild it using pipeline stage 1. |
| `GeoJSON/gadm41_IDN_2.json` | Obtain the [GADM 4.1](https://gadm.org/data.html) Indonesia level-2 boundary file separately, then extract it into this path. [GADM terms](https://gadm.org/license.html) restrict redistribution without permission. The public package excludes the GeoJSON and the centroid coordinates derived from it. |

The published inputs and outputs describe districts and cities. The join and the known limitations are documented in the [supplementary protocol](../docs/Supplementary_Data_Cleaning_and_Reconciliation_Protocol.docx).
