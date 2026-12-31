# Recruit Restaurant Visitor Forecasting & Stochastic Operations (v7)

Interactive Streamlit application for restaurant visitor forecasting, uncertainty quantification (**Context-Aware Gating + ACQR**), and stochastic inventory & staffing optimization (**ER-DRO Newsvendor + Two-Stage CVaR Staffing**).

## Features
- **Bilingual NLP Scenario Parser**: Translate Vietnamese/English operational queries into structured scenario parameters in real time.
- **Unbiased Data Loader**: Supports both real Recruit CSVs (`air_visit_data.csv`, `air_store_info.csv`, `air_reserve.csv`, `date_info.csv`) and an unbiased stratified synthetic simulator.
- **42-Day Out-of-Sample Benchmark**: Compares `Same-DOW Naive`, `P50`, `v6 ER-SAA`, and `v7 ACQR + ER-DRO + Morning-Update CVaR`.
- **Segment Diagnostics & Sensitivity Analysis**: Evaluates fairness across restaurant genres, day regimes, and Food Cost assumptions (25% / 35% / 45%).

## Quick Start
```bash
pip install -r requirements.txt
streamlit run app.py
```

See [HUONG_DAN_SU_DUNG.md](HUONG_DAN_SU_DUNG.md) for the complete Vietnamese user guide.
