# Human Patch Foraging and Early-Life Unpredictability

Code and data associated with the manuscript **“Human patch foraging links early-life unpredictability to uncertainty-driven overharvesting.”**

The study examines whether early-life unpredictability (ELU) is associated with how people value future rewards under uncertainty. Participants performed a sequential patch-foraging task and completed questionnaires measuring childhood unpredictability (QUIC), PTSD symptoms (PCL-5), and lifetime trauma exposure (LEC-5). We used a Bayesian structure-learning and uncertainty-adaptive discounting model to relate individual differences in fitted parameters to overharvesting relative to the Marginal Value Theorem (MVT). The project includes an original sample (*N* = 147) and an independent preregistered replication (*N* = 197).

## Repository structure

- `data/` — Behavioral, questionnaire, and processed data.
- `model/` — Julia model code, fitting scripts, simulations, and parameter-recovery analyses.
- `data_analysis_new/` — Python analysis notebooks, statistical outputs, and exploratory figures (including `BasicAnalysis.ipynb`).
- `replication sample/` — Files associated with the independent replication.
- `run_exp/` and `exp_struc/` — Experimental task and environment-structure files.
- `Publication Figures/` — Manuscript figures.

## Reproducing the analyses

The computational modeling is written primarily in **Julia**, and the statistical analyses and visualizations in **Python/Jupyter**. See `model/` for fitting and recovery code and `data_analysis_new/BasicAnalysis.ipynb` for behavioral and model-based analyses. Some scripts may require updating local data paths and installing their referenced packages before running.
