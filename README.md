
# Overview

This repository contains the code for an interpretable deep learning framework for Parkinson's disease detection from digital handwriting signals. It implements a CNN with stroke-level segmentation trained on data captured via a sensor-integrated pen, and applies dual Explainable AI methods (Integrated Gradients and Occlusion analysis) to identify the kinematic features and stroke phases most discriminative of PD.

## Findings

1. CNN with stroke-level segmentation achieved high classification accuracy for PD detection
2. Pen pressure and pen angle were the most discriminative features, confirmed by both Integrated Gradients and Occlusion analysis
3. According to attribution score analysis via integrated gradients and occlusion, falling phase of pen pressure (stroke release) was the most informative feature
4. Spatial constraint tasks (writing between parallel lines) yielded the highest discriminant accuracy
5. The framework provides clinician-interpretable insights, supporting digital handwriting as a scalable tool for PD screening and monitoring

## Experiments

- Participants (50 PD patients and 50 healthy controls) completed 15 handwriting tasks on standard paper, divided into multi-stroke (repeated pen lifts) and single-stroke (continuous drawing without lifting the pen) categories
- Task 3 was excluded due to inconsistent instruction compliance, leaving 14 usable tasks
- Only the 8 multi-stroke tasks (Tasks 1–2 and 4–9) were used for analysis, as stroke-level segmentation requires discrete pen-lift event

## Data

### Data description:

The dataset consists of CSV files, with one file per participant–task pair. Each file is a time-series table where rows represent timesteps and columns represent features.

For the experiment, both the original signals from the CSV files and derived values (e.g., pairwise combinations such as products and magnitudes) were used:

| Category        | Type                | Features |
|----------------|---------------------|----------|
| Raw            | Pressure      | Pressure |
| Raw            | Angle      | Angle |
| Raw            | Acceleration       | AccelX, AccelY, AccelZ |
| Raw            | Gyro           | GyroX, GyroY, GyroZ |
| Derived (Accel)| Pairwise products   | AccelX_mul_AccelY, AccelY_mul_AccelZ, AccelZ_mul_AccelX |
| Derived (Accel)| Pairwise magnitudes| AccelXY, AccelYZ, AccelXZ |
| Derived (Accel)| Combined            | AccelXYZ_mul, AccelXYZ |
| Derived (Gyro) | Pairwise products   | GyroX_mul_GyroY, GyroY_mul_GyroZ, GyroZ_mul_GyroX |
| Derived (Gyro) | Pairwise magnitudes| GyroXY, GyroYZ, GyroXZ |
| Derived (Gyro) | Combined            | GyroXYZ_mul, GyroXYZ |

### Segmentation of data:

The experiment supports multiple data segmentation strategies based on the pressure signal. The following options are available:

- Stroke-level segmentation at `pressure=0` - keep zeroes following strokes (most effective)
  
  <img src="docs/images/image-1.png" width="600">

- Stroke-level segmentation at `pressure=0` - remove zeros between strokes

  <img src="docs/images/image-2.png" width="600">

- Word-level segmentation - per writing task, determine n written characters, and divide the file by n largest pressure=0 spaces

  <img src="docs/images/image-5.png" width="600">

- Fixed-length segmentation (default length of 200)

  <img src="docs/images/image-3.png" width="600">
  

- Stroke Phase segmentation (rising, horizontal, falling pressure sections)

  <img src="docs/images/image-4.png" width="600">

The segmentation method can be selected via the configuration file.

Note: The above plots were created using the script `sequencing_visualizations.py`, described in further detail in the section of this document titled "Create sequencing method visualizations".

<br>

## Which code creates which figure

Figure and table numbers follow the submitted manuscript and may change during revision. This repository contains code only: participant data, trained models and result files are not included.

| Figure / Table | Content | Code to use | How to run |
|----------------|---------|-------------|------------|
| Table 1 | Participant characteristics, group comparison of age and sex | `plots/main/demographic_analysis.py` | [Compare age and sex between groups](#compare-age-and-sex-between-groups) |
| Figure 1 | Sensor pen, processing pipeline and stroke phases | No script (illustration). The rising / horizontal / falling split shown in the figure is implemented in `split_mountain_for_dataloader()` in `dataloader.py` | - |
| Figure 2A, 2B | Feature ranking over all stroke phases (A: IG, B: Occlusion) with Wilcoxon tests between adjacent ranks | 1. `plots/main/paper_attributions.py`, once with `IG` and once with `Occlusion` <br> 2. `plots/main/stat_test_barplot.py` → `Fig2_combined` (panels A, B) | [Recompute the attribution scores of the paper](#recompute-the-attribution-scores-of-the-paper), [Run statistical tests](#run-statistical-tests-and-create-attribution-figures) |
| Figure 2C, 2D | Attribution scores per stroke phase (C: IG, D: Occlusion) with Friedman tests across phases | Same two scripts → `Fig2_combined` (panels C, D), `Fig_stat_<method>_Friedman` | Same as Figure 2A, 2B |
| Figure 3A | Classification accuracy per task with 95% CIs | `plots/main/paper_task_accuracy.py` → `task_rank_results/Fig3a_task_accuracy_ci.png` | [Recompute the accuracy per task of the paper](#recompute-the-accuracy-per-task-of-the-paper) |
| Figure 3B, 3C | Feature x task attribution heatmaps (B: IG, C: Occlusion) | 1. `plots/main/paper_attributions.py`, once with `IG` and once with `Occlusion` <br> 2. `plots/main/plot_fig3.py` | [Recompute the attribution scores of the paper](#recompute-the-attribution-scores-of-the-paper), [Create heatmaps](#create-feature-vs-task-attribution-heatmaps) |
| eFigure 1 | Handwriting task sheets | No script | - |
| eFigure 2 | Segmentation method comparison (test accuracy curves) | 1. One training run per segmentation method (`version` in `configs/config.yaml`: 4 fixed-length, 3 word-level, 1 stroke-level) <br> 2. `plots/supplementary/train_log_analysis/plot.py` with `LOG_DIRS` / `LOG_NAMES` set to the three runs | [Plot test accuracy curves](#plot-test-accuracy-curves-from-training-logs) |
| eFigure 3 | Examples of the segmentation methods | `plots/supplementary/sequencing_visualizations.py` (v4: fixed-length, v3: word-level, v1: stroke-level) | [Create sequencing method visualizations](#create-sequencing-method-visualizations) |
| eFigure 4 | Model comparison (test accuracy curves) | 1. One training run per model (`model` in `configs/config.yaml`) <br> 2. `plots/supplementary/train_log_analysis/plot.py` with the default `LOG_DIRS` | [Plot test accuracy curves](#plot-test-accuracy-curves-from-training-logs) |
| eFigure 5 | Comparison of XAI methods on images | Not included in this repository | - |
| eFigure 6 | Feature ranking per stroke phase (a-c: IG, d-f: Occlusion) | `plots/main/stat_test_barplot.py` → `FigS_stat_<method>_Wilcoxon_paired_<rising\|horizontal\|falling>` | [Run statistical tests](#run-statistical-tests-and-create-attribution-figures) |
| eFigure 7 | Multi-stroke vs single-stroke tasks (test accuracy curves) | 1. One training run per task group (`tasks` in `configs/config.yaml`: multi-stroke `[1,2,4,5,6,7,8,9]`, single-stroke `[10,11,12,13,14,15]`) <br> 2. `plots/supplementary/train_log_analysis/plot.py` with `PLT_TITLE = "Multi Stroke vs Single Stroke"` <br> 3. `plots/supplementary/train_log_analysis/plot_accuracies.py` | [Plot test accuracy curves](#plot-test-accuracy-curves-from-training-logs) |
| eTable 1 | Python libraries | `requirements.txt` | [Setup for running code](#setup-for-running-code) |

`analyze_features.py` and `task_rank.py` need a trained model (`.pth`) and the `config.yaml` saved with it. The test accuracy curves are read from the `Accuracy/test` scalar in the TensorBoard logs, which is written by `train.py`.

<br>

## Setup for running code

### Create environment ([Anaconda](https://www.anaconda.com/download) installation required)

```bash
conda create -n env-name python=3.10
conda activate env-name
pip install -r requirements.txt
```

### Save dataset

Note: dataset classifies CTL, PD by filename (files starting with CTL → CTL class, starting with PD → PD class ). A numbering prefix such as `【31】_` before CTL / PD is allowed.

```bash
# Save dataset csvs to data folder:
.
├── data/
│   └── <filename>.csv # Example: CTL1_SMP_RL_20220801163522_【task2】.csv
│   └── <filename>.csv
│   └── ...

# Data files can be nested inside folders (all files will be located and loaded)
.
├── data/
│   └── task1/
│       └── <filename>.csv # Example: CTL1_SMP_RL_20220801163522_【task1】.csv
│       └── <filename>.csv
│   └── task2/
│       └── <filename>.csv # Example: CTL1_SMP_RL_20220801163522_【task2】.csv
│       └── <filename>.csv
```

<br>

## Train model

*Update config/config.yaml to change segmenation method, model, tasks, train parameters, etc.

```bash
# inside env-name conda env (after `conda activate env-name`)
python kfold_train_val.py
```

*Note: `train.py` is deprecated - please disregard.

<br>

## View training results

```bash
# Results are appended to the following:
.
├── outputs/
│   └── <datetime of training>/ # Example: 2026-03-10_12-12-56/
│       └── debug_splits/
│           └── fold<n>_participants.csv # List of participants per fold
│           └── test_participants.csv # List of test set participants
│       └── config.yaml # Model config values
│       └── <training run name>_summary.csv # Result val/test accuracies per each fold
│   └── fold<n>/
│       └── <Training log file> # Example: events.out.tfevents... (use for Tensorboard visualizations) 
│   └── models/
│       └── <model name>.pth # Example: ConvBlockClassifier_fold1_epoch5_best.pth
```

```bash
# To view Tensorboard output:
python -m tensorboard.main --logdir=outputs/
```

<br>

## Train model using WandB Sweep

Note: This requires a Weights & Biases (wandb) account. 
Run `wandb login` and paste the API key (from wandb.ai) before training.

1. Enable WandB
In configs/config.yaml:

```bash
use_wandb: true
```

2. Configure sweep

Edit:

```bash
sweep.yaml # Set params to sweep inside this file
```

3. Start sweep

```bash
wandb sweep sweep.yaml
```

4. Run sweep

```bash
python sweep_runner.py
```

Notes:

- Training is still run via kfold_train_val.py
- Metrics (train/val loss + acc) are logged to WandB
- K-fold results (latest + best) are saved to CSV
- Model saving follows save_mode in config

<br>

## Evaluate likelihood of PD per test sample

- Save evaluation data to a folder
- Run the following (pass evaluation data folder after `--data` arg):

```bash
python eval_pd_prob.py --data <evaluation data folder> --config <model_config>.yaml --model <model>.pth
```

- Results are saved in `eval_results/<model>_pd_prob.csv`.

<br>

## Create attribution (IG, Occlusion) plots

- Find the script `analyze_features.py` inside the folder `plots/main`.
- Place the model weights (.pth) and corresponding config.yaml to somewhere, then edit `MODEL`, `model_path`, and `config_path` in `analyze_features.py` to point to the model you want to analyze.
- Also edit the parameter `ATTRIBUTION` to switch between Integrated Gradients (IG) and Occlusion. Explanation for other parameters are in the code comments.
- For Occlusion, set `ZERO_CLIP_OCC = True` (the default is `False`). The paper clips the Occlusion scores at 0 at each time step before averaging over time.

- Run:

```bash
cd plots/main
python analyze_features.py
```

- Plots will be saved in `plots/main/attribution_plots/IG/` or `plots/main/attribution_plots/Occlusion/`.

- Each run also saves the stroke-level attribution scores used for the statistical tests and the paper figures into the `overall_agg-<TEMPORAL_AGG>_lik-<LIK_THRESH>/` subfolder:
  - `attribution_phases.npz` - keys `rising` / `middle` / `falling` (`middle` = horizontal phase), each `(n_strokes, 20 features)`
  - `attribution_tasks.npz` - keys `task1` ... `task9`, each `(n_strokes, 20 features)`

  Both files also contain `*_subjects` arrays with participant IDs, so do not commit or share them (`*.npz` is git-ignored).

<br>

## Recompute the attribution scores of the paper

- Used for Figure 2A–D and eFigure 6.

- The model analyzed in the paper (`ConvBlockClassifier_v1_256_epoch200`) was trained and evaluated with an earlier version of the code and an earlier export of the CSV files. The current `dataloader.py` splits the files and the strokes differently, so `analyze_features.py` on `data/` does not give the strokes and values of the paper.

- `plots/main/paper_attributions.py` recomputes them with the earlier code, which it takes from the git history (no checkout needed):
  - `a6f3e9e`: `dataloader.py` and `models/` (file-level 85/15 train/test split, preprocessing, model class),
  - `dfd4a75`: `split_mountain_for_dataloader()` (rising / horizontal / falling split). This commit is only on the remote branch `test_mountain_sequencing_ma5`, so fetch that branch first.

- It needs
  - the earlier CSV export in `data_/` at the repository root, as `data_/CTL/*.csv` and `data_/PD/*.csv` (another folder can be given with `--data-dir`),
  - `saved_models/ConvBlockClassifier_v1_256_epoch200.pth` and `outputs/ConvBlockClassifier_v1_256_epoch200/config.yaml`,
  - `data_/file_order.txt`. The earlier code shuffles the files in the order the file system lists them, so the train/test split changes from machine to machine. `file_order.txt` keeps the order of the machine where the paper's numbers were computed; copy it together with the CSV files. To create it again on that machine, add `--write-file-order`.

- Run (about 3 minutes for IG and 10 minutes for Occlusion on one GPU):

```bash
python plots/main/paper_attributions.py IG        --device cuda:0
python plots/main/paper_attributions.py Occlusion --device cuda:0
```

- The script prints the number of test files, test strokes and correctly classified strokes. For the paper they are 120, 3,100 and 2,569; other numbers mean a different split.

- It saves to `plots/main` (or `--out-dir`):
  - `Fig2a_IG_phases.npz` / `Fig2b_Occlusion_phases.npz` - the input of `stat_test_barplot.py`,
  - `Fig3Data/Fig3b_IG_tasks.npz` / `Fig3Data/Fig3c_Occlusion_tasks.npz` - the input of `plot_fig3.py`,
  - `paper_attributions_<method>.npz` - every correctly classified test stroke with its time-averaged attribution, participant, task and label, and the per-phase attribution.

  All of them contain participant IDs, so do not commit or share them.

<br>

## Run statistical tests and create attribution figures

- Used for Figure 2A–D and eFigure 6.

- Find the script `stat_test_barplot.py` inside the folder `plots/main`.

- It reads the per-phase attribution scores of both methods and
  - averages the stroke-level |attribution| within each participant (using the `*_subjects` arrays), so that all tests and plots use participants as the unit of analysis. The all-phase value of a participant is the mean of its three phase values,
  - ranks the 20 features by mean |attribution| and tests adjacent ranks with a paired, two-sided Wilcoxon signed-rank test (Bonferroni, k = 19),
  - tests each feature for a difference between the rising / horizontal / falling phases with a Friedman test (Bonferroni, k = 20), using the participants that have all three phases,
  - compares the falling phase with each of the other two phases with a paired, two-sided Wilcoxon signed-rank test (Bonferroni, k = 40; printed to the console only),
  - draws the ranked bar plots and the per-phase (rising / horizontal / falling) grouped bar plots (mean and SEM across participants).

- For the paper, first create `Fig2a_IG_phases.npz` and `Fig2b_Occlusion_phases.npz` in `plots/main` with `paper_attributions.py` (see [Recompute the attribution scores of the paper](#recompute-the-attribution-scores-of-the-paper)). Then create the output folders and run the script:

```bash
cd plots/main
mkdir -p png pdf
python stat_test_barplot.py
```

- To analyze another model with the current code instead, run `analyze_features.py` once with `ATTRIBUTION = "IG"` and once with `ATTRIBUTION = "Occlusion"`, and copy the two `attribution_phases.npz` files next to the script under the same names:

```bash
cp attribution_plots/IG/overall_*/attribution_phases.npz        Fig2a_IG_phases.npz
cp attribution_plots/Occlusion/overall_*/attribution_phases.npz Fig2b_Occlusion_phases.npz
```

- Test results are printed to the console. Figures are saved to `plots/main/png/` and `plots/main/pdf/`:
  - `Fig2_combined` - 4-panel figure (A, B: feature ranking over all phases, side by side; C, D: per-phase attribution, one below the other)
  - `Fig_stat_<method>_Friedman` - per-phase grouped bar plot for one method
  - `FigS_stat_<method>_Wilcoxon_paired_<combined|rising|horizontal|falling>` - ranked bar plots (all phases / each phase)

<br>

## Create feature vs task attribution heatmaps

- Used for Figure 3B–C.

- Find the script `plot_fig3.py` inside the folder `plots/main`.

- For each task, it averages the attribution scores first within each participant (using the `task<N>_subjects` arrays) and then across participants, the same unit as in Figure 2. It draws the feature x task heatmaps for IG and Occlusion side by side, with the number of participants of each task.

- For the paper, first run `paper_attributions.py` once with `IG` and once with `Occlusion` (see [Recompute the attribution scores of the paper](#recompute-the-attribution-scores-of-the-paper)). It saves the two input files to `plots/main/Fig3Data/`. Then run:

```bash
cd plots/main
python plot_fig3.py --data-dir Fig3Data --out Fig3_heatmaps.png --title "Attribution scores per task"
```

- To analyze another model with the current code instead, run `analyze_features.py` once with `ATTRIBUTION = "IG"` and once with `ATTRIBUTION = "Occlusion"` (set `ZERO_CLIP_OCC = True` for the clipping used in the paper), and copy the two `attribution_tasks.npz` files into one folder under the names the script expects:

```bash
cd plots/main
mkdir -p Fig3Data
cp attribution_plots/IG/overall_*/attribution_tasks.npz        Fig3Data/Fig3b_IG_tasks.npz
cp attribution_plots/Occlusion/overall_*/attribution_tasks.npz Fig3Data/Fig3c_Occlusion_tasks.npz
python plot_fig3.py --data-dir Fig3Data --out Fig3_heatmaps.png --title "Attribution scores per task"
```

- Relative paths are resolved from the script folder (change with `--base`). Run without arguments, the script looks for the two folders `Fig3Data_old/` and `Fig3Data_current/` and draws one figure for each (used to compare two analysis runs).

<br>

## Recompute the accuracy per task of the paper

- Used for Figure 3A.

- `plots/main/paper_task_accuracy.py` classifies the whole test set with the earlier code (`a6f3e9e`), counts the correct strokes per task and adds 95% CIs, which come from resampling the test participants of each task with replacement (2,000 iterations). `task_rank.py` uses the current `dataloader.py` and does not give the numbers of the paper.

- It needs the same model, config, earlier CSV export and `file_order.txt` as `paper_attributions.py` (see [Recompute the attribution scores of the paper](#recompute-the-attribution-scores-of-the-paper)). Run:

```bash
python plots/main/paper_task_accuracy.py --device cuda:0
```

- The script prints the number of test files, test strokes and correctly classified strokes. For the paper they are 120, 3,100 and 2,569; other numbers mean a different split.

- It saves `paper_task_accuracy.csv` and `Fig3a_task_accuracy_ci.png` / `.pdf` to `plots/main/task_rank_results/` (or `--out-dir`). These files contain no participant IDs.

<br>

## Create task rank plot

- Find the script `task_rank.py` inside the folder `plots/main`.

- Edit `model_path` and `config_path` in `task_rank.py` to point to the model you want to analyze.

- Then run:

```bash
cd plots/main
python task_rank.py
```

Task rank plot `task_accuracies_plot.png` will be saved inside `plots/main/task_rank_results` folder.

<br>

## Create sequencing method visualizations

- Find the script `sequencing_visualizations.py` inside the folder `plots/supplementary`.

- `sequencing_visualizations.py` generates example plots demonstrating the five sequencing methods implemented in the project, described in the "Overview" section of this document under "Segmentation of data".

- Run:

```bash
cd plots/supplementary
python sequencing_visualizations.py
```

- Example visualizations for all five sequencing methods will be generated and saved to the output directory `plots/supplementary/sequencing_plots`.

<br>

## Plot test accuracy curves from training logs

- Used for eFigures 2, 4 and 7.

- Find the scripts inside the folder `plots/supplementary/train_log_analysis`.

- `plot.py` reads TensorBoard event files, plots the test accuracy of several runs in one figure, and saves the curves and the maximum accuracy per run.

- It reads the scalar `Accuracy/test`, which is logged by `train.py` (single train/test split). For logs created with `kfold_train_val.py`, change `TAG` (e.g. to `Acc/val`).

- Copy the log folders (the folders containing `events.out.tfevents.*`) into `logs/`, one folder per run:

```bash
.
├── plots/supplementary/train_log_analysis/
│   └── logs/
│       └── Model_Comparison/
│           └── CNN/
│           └── LSTM/
│           └── BiLSTM_Attention/
│           └── Transformer/
```

- Edit `LOG_DIRS`, `LOG_NAMES` and `PLT_TITLE` at the top of `plot.py` to select the runs to compare (default: the model comparison above), then run:

```bash
cd plots/supplementary/train_log_analysis
python plot.py
```

- Results are saved in `plots/supplementary/train_log_analysis/plots/`:
  - `<PLT_TITLE>_plot.png` - accuracy curves
  - `<PLT_TITLE>_Accuracy.csv` - accuracy per step (one column per run)
  - `<PLT_TITLE>_summary_max.txt` - maximum accuracy per run

- `plot_accuracies.py` re-draws the multi-stroke vs single-stroke comparison from the CSV created by `plot.py` (`PLT_TITLE = "Multi Stroke vs Single Stroke"`, `LOG_NAMES = ["Multi Stroke", "Single Stroke"]`). Copy the CSV next to the script and run:

```bash
cd plots/supplementary/train_log_analysis
cp plots/Multi_Stroke_vs_Single_Stroke_Accuracy.csv .
python plot_accuracies.py
```

<br>

## Compare age and sex between groups

- Used for Table 1.

- Find the script `demographic_analysis.py` inside the folder `plots/main`.

- It summarises age and sex per group and compares the groups (age: independent-samples t-test, Welch's t-test and Mann-Whitney U test with Shapiro-Wilk and Levene checks; sex: chi-squared test with and without Yates correction and Fisher's exact test).

- It also prints effect sizes with 95% confidence intervals, in the same direction as the tests (CTL - PD): mean age difference (pooled SD and Welch), Cohen's d, rank-biserial correlation, difference in the proportion of males (Newcombe and Wald) and the odds ratio (Woolf). The `SUMMARY TEXT` block gives these in the form used for the manuscript.

- Participant data are not part of this repository. Prepare a CSV file with one row per participant and the columns `group` (`CTL` or `PD`), `sex` (`M` or `F`) and `age`. Keep it outside the `data/` folder (every CSV file in `data/` is loaded as a handwriting recording) and do not commit it.

```bash
cd plots/main
python demographic_analysis.py --csv /path/to/demographics.csv
```

- Results are printed to the console.
