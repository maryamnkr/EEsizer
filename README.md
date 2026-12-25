# EEsizer: reproduction and operating-point feedback study (CS877 Deliverable 3, release `d3-final`)

Maryam Naseem Khan (Reg. No. 624372), NUST SEECS, CS877 Artificial Intelligence and Machine Learning.

This repository reproduces **EEsizer** (C. Liu and D. Chitnis, "EEsizer: LLM-Based AI Agent for Sizing of Analog and Mixed Signal Circuit", *IEEE TCAS-I*, vol. 73, no. 6, 2026, doi:10.1109/TCSI.2025.3646359; original code: https://github.com/eelab-dev/EEsizer). It then tests whether richer operating-point (OP) feedback helps the agent when a small, free language model is used.

**Status: partially reproduced.** With Gemini 3.6 Flash the agent reaches the paper's success rate (10/10) but needs more iterations (7.7 vs. about 1.5 reported). The paper's own model (Gemini 2.0 Flash) has been retired.

## Main findings (details in `paper/CS877_624372_MaryamNaseemKhan.pdf`)

| Finding | Evidence |
|---|---|
| Model size decides success: 10/10 (Gemini 3.6 Flash) vs. 2/10 (Gemini 3.5 Flash-Lite), same task and prompts, p < 0.001 | Table I, Fig. 3 |
| Structured OP feedback raises small-model success from 2/10 to 5/10 (direction) and 6/10 (target window) and cuts LLM calls per successful design from 264 to 59; not yet significant (p = 0.17) | Tables I, II, IV; Figs. 1, 4 |
| Prompt wording does not matter (neutral prompts 1/6 vs. 2/10) | Tables I, V |
| On the OTA the agent succeeds (3/12) where Bayesian optimisation and random search fail (0/20), p = 0.04 | Table I, Fig. 1 |
| The reference OP check cannot detect triode; the bandwidth metric is undefined at negative gain | Section IV-H |

## Repository layout

```
make_results.py                 regenerates every table and figure from the raw files
raw_data/EEsizer_logs/          raw result files (do not edit)
  d3/attempts_d3.csv            one row per agent run, free-tier models (48 runs)
  d3/iterations_<condition>.csv one row per iteration of every run (gain, BW, PM, checks, full netlist)
  d3/baselines_d3.csv           Bayesian optimisation and random search, 10 seeds per circuit
  d3/*_attemptNN.log            full LLM conversation and simulator output of each run
  d3/preparation.log            the agent's preparation step for each circuit
  attempts_summary_paid.csv     reproduction runs with Gemini 3.6 Flash (10 runs)
  attempts_summary_novelty.csv  OP feedback v1 runs with Gemini 3.6 Flash (18 runs)
  *.log, iterations*.csv        logs of those earlier runs
results/                        output of make_results.py (tables as .csv and .tex, figures as .pdf and .png)
notebooks/                      Colab notebooks that produced the raw data
paper/                          Results and Discussion (LaTeX source, figures, PDF)
manuscript_plan/                one-page manuscript plan
```

## How to regenerate every number

Requirements: Python 3.9+ with `pandas numpy scipy matplotlib` (`pip install pandas numpy scipy matplotlib`). No API key or simulator is needed: the script reads only the raw files.

Run all commands from the repository root.

**Everything at once:**

```bash
python make_results.py --logs raw_data/EEsizer_logs --out results
```

**One item at a time:**

| Item in the report | Command | Output file(s) in `results/` |
|---|---|---|
| Table I, main results | `python make_results.py --logs raw_data/EEsizer_logs --out results --only table1` | `table1_main_results.csv/.tex` |
| Table II, statistical tests | `python make_results.py --logs raw_data/EEsizer_logs --out results --only table2` | `table2_significance.csv/.tex` |
| Table III, literature comparison | none (qualitative table written by hand in `paper/main.tex`) | – |
| Table IV, cost per successful design | `python make_results.py --logs raw_data/EEsizer_logs --out results --only table5` | `table5_cost_per_success.csv/.tex` |
| Table V, failure categories and stability | `python make_results.py --logs raw_data/EEsizer_logs --out results --only table4` | `table4_diagnostics.csv/.tex`, `run_diagnostics.csv` |
| Fig. 1, success rates | `python make_results.py --logs raw_data/EEsizer_logs --out results --only fig1` | `fig1_success_rate.pdf/.png` |
| Fig. 2, iterations to success | `python make_results.py --logs raw_data/EEsizer_logs --out results --only fig2` | `fig2_iterations.pdf/.png` |
| Fig. 3, effect of model size | `python make_results.py --logs raw_data/EEsizer_logs --out results --only fig5` | `fig5_model_size.pdf/.png` |
| Fig. 4, cost per successful design | `python make_results.py --logs raw_data/EEsizer_logs --out results --only fig4` | `fig4_cost.pdf/.png` |
| Fig. 5, gain trajectories | `python make_results.py --logs raw_data/EEsizer_logs --out results --only fig3` | `fig3_gain_trajectories.pdf/.png` |
| Per-run failure list (supplementary) | `python make_results.py --logs raw_data/EEsizer_logs --out results --only table3` | `table3_failures.csv/.tex` |

The script file names follow the order in which they were created, while the paper numbers its figures and tables by where they appear. The table above maps one to the other.

A few numbers in the text come from small one-off calculations rather than from a table:
- The pooled tests and the model-by-feedback interaction test (Table II, last rows) use the success counts in Table I. The pooled tests use `scipy.stats.fisher_exact`. The interaction test is a Wald test on Haldane-corrected log odds ratios.
- Counts quoted in Section IV-G (devices flagged by the OP check, share of iterations passing each specification, negative-gain designs passing the bandwidth check) come from `raw_data/EEsizer_logs/d3/iterations_*.csv` and the `*_attemptNN.log` files.

## How to rerun the experiments (needs a free Gemini API key)

1. Open `notebooks/EEsizer_D3_experiments.ipynb` in Google Colab.
2. Add your key under **Secrets** with the name `GEMINI_API_KEY`. Never paste a key into a cell.
3. Run the cells in order. Cell 2 chooses the circuits, models, feedback modes and number of runs. Cell 8b runs the queue and resumes automatically after a quota pause. Cell 10 runs Bayesian optimisation and random search.
4. Results are written to `EEsizer_logs/d3/` on Google Drive. Copy that folder to `raw_data/` and run `make_results.py`.

The free tier allows about 500 requests per model per day, which is enough for about 10 runs. The 3.6 Flash runs used the earlier notebooks `EEsizer_Rload_Gemini_v2.ipynb` (reproduction) and `EEsizer_Rload_Gemini_v3_novelty.ipynb` (OP feedback v1) on the paid tier.

## Experimental settings (summary)

- **Circuits** (from the original repository): R-load common-source amplifier (targets 20 dB, 1 MHz, 60°) and 5T-OTA with source-follower output (40 dB, 1 MHz, 60°). Both use the 180 nm model and ngspice.
- **Success**: every specification within 5% of its target, and the authors' OP check passes. This is the authors' criterion, kept unchanged.
- **Budget**: at most 20 iterations or simulations per run for every method.
- **Feedback modes**: `flag` (authors), `op_direction` (OP feedback v1), `op_window` (OP feedback v2: 0.10 V ≤ Vov ≤ 0.20 V, Vds − Vdsat ≥ 0.10 V). **Prompt modes**: `authors`, `neutral`.
- **Repetitions**: 10 runs per main R-load condition, 6 for the others. BO and random search use seeds 0–9.

## Known issues in the reference code (see Section IV-H)

- The OP check tests only `vgs - vth < 0` and therefore cannot detect triode operation.
- When the gain never exceeds 0 dB, the bandwidth function returns the end of the sweep (10 GHz) and the design passes the bandwidth specification.
- The released Gemini notebook uses the op-amp prompts and code path rather than the per-circuit setup described in the paper.
