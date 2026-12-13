# SemCG — Semantic Coactivation Graphs

Code for *Semantic Co-activation Graphs: Linking Functional and Semantic Understanding of Cardiac MRI Classifiers* (MIDL 2027 submission).

A SemCG explains a trained CNN at one layer in four phases. **Mapping**: each neuron (channel) gets a concept profile s_i, the IoU between its top-activation mask and the LV/RV/MYO masks at end-diastole and end-systole (S, Eq. 2), and every pair of neurons gets a coactivation R_ij, the Spearman correlation of their pooled activations across patients (Eq. 3). **Alignment**: the alignment coefficient r_align correlates positive coactivation with the cosine similarity Q of concept profiles (Definition 4), and the SemCG is the graph of neurons with edges R_ij ≥ θ (Definition 5). **Clustering**: Louvain partitions the graph and each cluster is described by its neurons' dominant concepts. **Evaluation**: each cluster is ablated (activations set to zero) and the change in predicted probabilities (ΔKL, Eq. 7) and the flip rate are compared with size-matched random groups of neurons.

![SemCG workflow: mapping, alignment, clustering and evaluation phases](figs/semcg_workflow.png)

*SemCG workflow* ([PDF](figs/semcg_workflow.pdf)).

## Install

```bash
conda create -n semcg python=3.11 && conda activate semcg
pip install -r requirements.txt     # includes CineMA, pinned to the commit used for training
```

## Data and checkpoints

Everything lives under one results root (default `/media/kislay/New Volume/Turab/results/cinema_reproduction`):

```bash
export CINEMA_RESULTS_ROOT="$PWD/cinema_results"
python scripts/download_checkpoints.py --dataset acdc          # verified by SHA-256, see checkpoints/manifest.json
python scripts/download_checkpoints.py --dataset mnms2
```

```text
$CINEMA_RESULTS_ROOT/
  architecture_bank/2d/
    acdc_sax_mid_2d/<model>/stacked/imagenet/seed_<n>/best_val_mcc.pt     (+ probability_ensemble/metrics.json for Figure 5)
    mnms2_lax_4c/<model>/stacked/imagenet/seed_<n>/best_val_mcc.pt
  processed/
    acdc/     train/, test/, train_metadata.csv, test_metadata.csv
    mnms2/    train/, val/, test/, {train,val,test}_metadata.csv
```

The MRI data are not distributed; obtain ACDC and M&Ms-2 under their licences and prepare them with CineMA. SemCG uses seed-0 checkpoints. The "Test" cohort of the paper is the official validation and test splits pooled (ACDC 60, M&Ms-2 140 patients), so the official test split is not held out from this analysis.

## Reproduce the paper

| Output | Command | Produced from |
|---|---|---|
| All per-model results | `python run_semcg.py --dataset acdc` and `--dataset mnms2` | writes `semcg_outputs/<dataset>/` |
| Table 1 (r_align) | `python make_paper_figures.py semcg_outputs` → `paper/table1.{csv,tex}` | `semantic_granularity_all.csv`: `alignment_train_r`, `alignment_eval_r` |
| Table 2 (ablation) | same → `paper/table2.{csv,tex}` | `<model>_ablation.csv`, cluster-size-weighted means of `kl`, `rnd`, `flip` |
| Figure 2 (composition) | same → `paper/figure2.{pdf,png}`, `figure2_<dataset>.csv` | `<model>_enrichment.csv`: share k / Σk per cluster |
| Figure 3 (per-cluster ΔKL, flip) | same → `paper/figure3.{pdf,png}`, `figure3_<dataset>.csv` | `<model>_ablation.csv`, ranked by `kl` |
| Figure 5 (test ROC AUC) | same → `paper/figure5.{pdf,png,csv}` | `probability_ensemble/metrics.json` of the architecture bank (3-seed ensemble) |

Options: `--models resnet34 densenet121` runs a subset, and `--output DIR` changes the output root. One architecture takes roughly 10–40 minutes on an RTX 4090.

Files per model in `<output>/<dataset>/`: `<model>_scag.npz` (`X` = S, `labeled`, `R_train`, `R_eval`, `Q`, `X_anatomy`, `X_phase`, `X_anatomy_phase`), `<model>_semantic_granularity.csv`, `<model>_enrichment.csv`, `<model>_ablation.csv`, `<model>_clusters.csv` (cluster membership of every graph neuron), and `<model>_thresholds.csv` (τ_i). The run-level files are `summary.csv` and `semantic_granularity_all.csv`.

To check a re-run against a reference: `python scripts/compare_outputs.py reference_outputs/acdc semcg_outputs/acdc`.

## Module map

| Module | Paper | Contents |
|---|---|---|
| `semcg/config.py` | all hyperparameters | `SemCGConfig` (α = 0.005, η = 0.015, θ = 0.35, permutation counts, seeds: graph 42, alignment 7, area 3, stability 0, ablation 2) and a `DatasetSpec` per dataset; its docstring maps paper symbols to code names |
| `semcg/data.py` | §4.1, App. A/C | ACDC and M&Ms-2 datasets, splits, evaluation cohort, sequential loaders |
| `semcg/models.py` | App. C | `EDES2DClassifier`, `load_classifier`, `feature_layer(model, name=None)` |
| `semcg/activations.py` | Def. 1 | `extract_activations(model, loader, layer, device)` |
| `semcg/concepts.py` | Def. 2–3, Eq. 2, App. B | `phase_encode`, `activation_thresholds` (τ_i), `concept_profiles` (S), `labelled_neurons` (I), `VOCABULARIES` |
| `semcg/coactivation.py` | Eq. 1, 3, 4, Def. 4 | `pooled_activations`, `coactivation_matrix` (R), `semantic_similarity` (Q), `alignment` (r, z, p) |
| `semcg/graph.py` | Def. 5, §3.3 | `SemCG` (graph, clusters largest first, labelled nodes, labels d_i, `membership()`), `build_semcg` |
| `semcg/composition.py` | §4.3, Fig. 2 | `cluster_enrichment` (hypergeometric + BH), `cluster_composition` |
| `semcg/ablation.py` | Eq. 7, §4.4 | `zero_channels`, `predict_probabilities`, `kl_divergence`, `flip_rate`, `cluster_ablation` |
| `semcg/graph_statistics.py` | supplementary | purity/AMI/assortativity, soft Δ, thresholded alignment, density-matched θ*, seed stability, area coupling |
| `semcg/pipeline.py` | §3 | `run_model`, `analyse_layer` → `SemCGResult` (τ_i, S, I, R_train, R_eval, Q, SemCG, clusters, statistics, ablation table) |
| `semcg/reporting.py` | Tables 1–2, Fig. 2/3/5 | output writers and table/figure builders |

Notation in code: `S` (saved as `X` in the npz) has a zero background column 0, so that column j is the phase-encoded label j (1–3 = RV/MYO/LV at ED, 4–6 at ES). A neuron is labelled when max_j S_ij ≥ η. The anatomy and phase vocabularies sum the matching anatomy × phase columns.

## Extending

**Another layer (concept tracing).** Nothing assumes the last layer. Each checkpoint lists its candidate layers in `model.feature_layer_candidates`:

```python
model = load_classifier(tag, cfg)
for layer in model.feature_layer_candidates:
    result = analyse_layer(tag, model, train_loader, eval_loader, cfg, layer=layer)
    save_model_outputs(result, cfg, prefix=f"{tag}_{layer}")
```

**A new explanation module (e.g. per-patient explanations).** Build on the `SemCGResult` instead of re-deriving it. You get per-neuron activations from `extract_activations` and `pooled_activations`, plus `result.S`, `result.thresholds`, `result.R_eval`, `result.semcg.clusters`, `result.semcg.membership(...)`. The classifier head is `model.classifier` (one `nn.Linear` after global average pooling). Interventions use `with zero_channels(layer, neurons): ...` or `predict_probabilities(model, loader, device, layer, ablate=neurons)`. Put the module in `semcg/` and keep `pipeline.py` unchanged.
