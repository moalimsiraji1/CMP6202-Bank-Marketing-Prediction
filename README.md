# Bank marketing prediction

This project investigates term-deposit subscription using a reduced view of UCI Bank Marketing `bank.csv`. The analysis compares classification models and evaluates their predictive performance.

## Dataset and provenance
Moro, S., Rita, P. and Cortez, P. (2014), Bank Marketing [Dataset], UCI Machine Learning Repository, https://doi.org/10.24432/C5K306. CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. The 4,521-record sample contains 4,000 no / 521 yes. Two public mirrors were retrieved as text and their 4,521 full 17-field records matched in order:
- https://raw.githubusercontent.com/z-o-e/bank_data_analysis/master/bank.csv
- https://raw.githubusercontent.com/Lakshya-Ag/Bank-Marketing-Logistic-Regression/master/bank.csv

On 3 December 2026 the 4,521 complete sample records were matched to the official 45,211-row UCI parent CSV (https://archive.ics.uci.edu/static/public/222/data.csv), normalising missing-value markers to unknown. All 321 feature-and-target group counts recalculated from the matched sample agreed with both local CSVs. The official 10% sample ZIP remains inaccessible; this establishes parent membership, not the exact official sample selection. The five selected variables and target were grouped into 321 observed combinations and expanded by their frequencies. This preserves the reduced joint distribution, not the original IDs, row order or other fields. No individual records have been fabricated, and repeated reduced patterns are not necessarily duplicate customers. The original records were not retained in the package. The primary model excludes duration. The post-call comparison includes it only as a retrospective demonstration, not a deployable pre-call predictor.

## Run
1. Install Python 3 and `python -m pip install -r requirements.txt`.
2. Run `python analysis.py` from the project folder, or open `Bank_Marketing_Prediction.ipynb` and run all cells (keep the script and CSV beside the notebook). For Colab upload these files to the working directory.
3. Results are written to `results/` and expanded data to `bank_model_data.csv`.
4. Independently download `bank.csv` from https://archive.ics.uci.edu/dataset/222/bank+marketing (or the original ZIP) and run `python verify_source.py path/to/bank.csv` to check exact grouped frequencies. The exact official sample-file comparison remains outstanding. To repeat the parent membership check, download the full official data.csv and either sample mirror, then run `python verify_parent.py path/to/data.csv path/to/bank.csv`.
