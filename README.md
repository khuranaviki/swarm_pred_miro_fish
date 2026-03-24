# SwarmPred + MiroFish

**Multi-agent ensemble prediction system with collaborative intelligence layers.**

SwarmPred trains a swarm of LightGBM agents, each specializing in different feature subsets, then fuses their predictions through a confidence-weighted market. MiroFish adds inter-agent debate, knowledge graphs, post-error interrogation, and dual-environment validation — turning independent models into a reasoning collective.

---

## Benchmark Results

Tested on 4 datasets (3 public HuggingFace + 1 private 868K-row enterprise dataset):

| Dataset | Type | Rows | Features | Baseline | MiroFish | Delta | Grade |
|---------|------|------|----------|----------|----------|-------|-------|
| **California Housing** | Regression | 20,640 | 8 | R2 = 0.636 | **R2 = 0.806** | +0.171 (+26.9%) | D -> D |
| **Adult Income** | Binary | 48,842 | 14 | AUC = 0.907* | **AUC = 0.906** | ~parity | A |
| **Telco Churn** | Binary | 7,043 | 30 | AUC = 0.872 | **AUC = 0.903** | +0.031 | B -> A |
| **Delhivery Attrition** | Binary | 868,000 | 232 | — | **AUC = 0.805** | — | — |

\* Adult Income baseline from prior SwarmPred run (0.9071 AUC).

**Key finding:** MiroFish's debate and dual-environment validation improve accuracy, not just interpretability. The CA Housing +27% R2 gain and Telco Churn grade-level improvement (B to A) are the standout results.

Each benchmark also generates a **plain-English domain insight report** — see [Example Reports](#example-reports).

---

## How It Works

### Core Architecture

```
Input Data (CSV / JSON / Parquet)
  |
  v
[Auto-Profiling] --> detect problem type, encode categoricals, generate temporal features
  |
  v
[Feature Clustering] --> partition features into agent specializations
  |                       (cluster_overlap strategy: Agent 1 gets ALL, others get 60-80% subsets)
  v
[6 LightGBM Agents] --> each trains on its feature slice
  |                      Types: TEMPORAL, VOLUME, STRUCTURAL, SPATIAL, MOMENTUM, NOISE
  |
  v
[Per-Batch Training Loop]
  |
  |---> [Individual Predictions]
  |---> [Inter-Agent Debate]        <-- MiroFish: LLM reweights agents per batch
  |---> [Dual-Env Validation]       <-- MiroFish: penalize fragile agents
  |---> [Anomaly Engine]            CRPS-based out-of-distribution detection
  |---> [Prediction Market]         confidence-weighted ensemble consensus
  |---> [Stacking Meta-Learner]     Ridge/LogisticRegression on agent predictions
  |---> [Graph Memory Ingestion]    <-- MiroFish: build knowledge graph
  |
  |--- After each batch ---
  |---> [Post-Error Interrogation]  <-- MiroFish: LLM analyzes worst predictions
  |---> [Evolution]                 mutate hyperparams, transforms, features
  |
  |--- After training ---
  |---> [Report Agent]              <-- MiroFish: generate domain insight narrative
  |
  v
Final Model + Domain Report
```

### MiroFish Intelligence Layers

| Module | File | What It Does |
|--------|------|-------------|
| **Inter-Agent Debate** | `pipeline/debate.py` | After predictions, agents publish reasoning. An LLM mediator evaluates quality and adjusts confidence weights (0.1x-2.0x). |
| **Graph Memory** | `pipeline/graph_memory.py` | NetworkX knowledge graph tracks agent-context reliability, error-causing features, agent alliances, and regime transitions. |
| **Post-Error Interrogation** | `pipeline/interrogation.py` | After high-error batches, LLM interrogates agents about worst predictions. Produces actionable feature transforms and confidence adjustments. |
| **Dual-Environment Validation** | `pipeline/dual_env.py` | Runs predictions on normal + perturbed data. Agents whose predictions diverge are flagged as fragile and penalized. |
| **Narrative Report Agent** | `pipeline/report_agent.py` | ReACT-style report generator that queries all data sources and produces a plain-English domain insight report. |
| **Temporal Memory Decay** | `pipeline/agents.py` | Exponential decay (0.85 per consolidation) on episode memory. Old episodes fade; recent patterns dominate. |
| **Agent Personas** | `pipeline/agents.py` | Each agent type gets a reasoning persona that shapes LLM analysis and debate behavior. |

### Base SwarmPred Modules

| Module | File | Purpose |
|--------|------|---------|
| **Ingest** | `pipeline/ingest.py` | Load CSV/JSON/Parquet, auto-encode categoricals, handle missing values |
| **Profiler** | `pipeline/profiler.py` | Auto-detect problem type (regression, binary, multiclass), compute data statistics |
| **Target** | `pipeline/target.py` | Target column validation and preprocessing |
| **Advisor** | `pipeline/advisor.py` | DataAdvisor: normalize-by-group, add group stats, stratified temporal splits |
| **Clusterer** | `pipeline/clusterer.py` | Partition features into agent specializations via clustering |
| **Splitter** | `pipeline/splitter.py` | Train/validation/test splitting with stratification |
| **Batch Generator** | `pipeline/batch_generator.py` | Generate training batches with configurable size caps |
| **Trainer** | `pipeline/trainer.py` | LightGBM training with cold-start and warm-start round strategies |
| **Evaluator** | `pipeline/evaluator.py` | Compute metrics (R2, MAE, AUC, F1, accuracy) and assign letter grades |
| **Evolution** | `pipeline/evolution.py` | Mutate agent hyperparameters, feature transforms, and feature subsets between batches |
| **Feedback** | `pipeline/feedback.py` | Post-batch feedback loop: identify worst agents, compute improvement signals |
| **Coordinator** | `pipeline/coordinator.py` | Orchestrate the full batch loop: train -> predict -> debate -> evolve |
| **Orchestrator** | `pipeline/orchestrator.py` | High-level pipeline orchestration and state management |
| **Problem Detector** | `pipeline/problem_detector.py` | Detect data quality issues, class imbalance, feature leakage |
| **Safe Eval** | `pipeline/safe_eval.py` | Sandboxed evaluation of LLM-generated feature transform expressions |

---

## Quick Start

### Installation

```bash
git clone https://github.com/YOUR_USERNAME/swarm_pred_miro_fish.git
cd swarm_pred_miro_fish
pip install -r requirements.txt
```

### Basic Run (SwarmPred only)

```bash
python run_generic_batched.py --data your_data.csv --target TargetCol
```

### Full MiroFish Run

Create a `config.json`:

```json
{
  "data_path": "your_data.csv",
  "target_col": "target",
  "output_dir": "results/my_run",
  "max_batches": 20,
  "max_agents": 6,
  "algorithm": "lightgbm",
  "feature_strategy": "cluster_overlap",
  "train_ratio": 0.80,
  "leakage_threshold": 0.90,
  "enable_debate": true,
  "enable_dual_env": true,
  "enable_interrogation": true,
  "interrogation_interval": 3,
  "enable_report": true,
  "graph_memory": true
}
```

```bash
export OPENAI_API_KEY=sk-...
python run_generic_batched.py --config config.json
```

### API Server

```bash
python api_server.py
# FastAPI server at http://localhost:8000
# Upload CSV, start runs, poll status, download results
```

---

## Configuration Reference

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `data_path` | str | required | Path to CSV, JSON, or Parquet file |
| `target_col` | str | required | Name of the target column |
| `output_dir` | str | `"output"` | Directory for results, checkpoints, reports |
| `max_batches` | int | `20` | Maximum training batches |
| `max_agents` | int | `6` | Number of agents in the swarm |
| `algorithm` | str | `"lightgbm"` | Base learner algorithm |
| `feature_strategy` | str | `"cluster"` | `"cluster"` or `"cluster_overlap"` (MiroFish) |
| `train_ratio` | float | `0.80` | Train/validation split ratio |
| `leakage_threshold` | float | `0.90` | Auto-drop features with correlation > threshold |
| `drop_columns` | list | `[]` | Explicit columns to drop (domain-knowledge leakage) |
| `cross_batch_size` | int | `null` | Cap batch size for large datasets |
| `coldstart_rounds` | int | `200` | LightGBM rounds for cold-start batches |
| `warmstart_rounds` | int | `80` | LightGBM rounds for warm-start batches |
| `stop_mode` | str | `"auto"` | `"auto"` (convergence) or `"manual"` (run all batches) |
| **MiroFish Features** | | | |
| `enable_debate` | bool | `false` | Enable inter-agent LLM debate |
| `enable_dual_env` | bool | `false` | Enable dual-environment fragility testing |
| `enable_interrogation` | bool | `false` | Enable post-error LLM interrogation |
| `interrogation_interval` | int | `3` | Run interrogation every N batches |
| `enable_report` | bool | `false` | Generate domain insight report after training |
| `graph_memory` | bool | `false` | Build agent-feature-context knowledge graph |

---

## Leakage Detection

The pipeline includes a multi-layer leakage filter that runs before training:

1. **Pearson correlation** — drops features with |corr| > `leakage_threshold` vs target
2. **NaN-pattern detection** — catches features where NaN/non-NaN perfectly separates classes (common in post-outcome columns)
3. **Conditional leakage** — flags low-cardinality features where a single value maps to 95%+ of the positive class
4. **Explicit domain drops** — `drop_columns` config for features that are only known after the target event (requires business context)

**Why statistical detection isn't enough:** True leakage requires domain knowledge — what information exists *before* vs *after* the prediction target. Use `drop_columns` for columns that are consequences of the outcome, not causes.

---

## Benchmark Suite

### Download Public Datasets

```bash
python benchmark/download_datasets.py
```

Downloads California Housing, Adult Income, Telco Churn, and Covertype from HuggingFace/sklearn.

### Run A/B Comparison

```bash
# All datasets
python benchmark/run_comparison.py --max-batches 20

# Specific dataset
python benchmark/run_comparison.py --datasets telco_churn --max-batches 15

# MiroFish only (skip baseline)
python benchmark/run_comparison.py --datasets california_housing --skip-baseline
```

### Run on Your Own Dataset

```bash
python run_generic_batched.py --data /path/to/your_data.csv --target your_target_col --config config.json
```

The pipeline auto-detects problem type (regression, binary, multiclass), encodes categoricals, and handles missing values.

---

## Example Reports

MiroFish generates plain-English domain insight reports after training. Each report includes:

- **What Drives [Outcome]** — top factors grouped by theme with importance percentages
- **How We Figured This Out** — methodology in non-technical language
- **Surprising Findings** — counterintuitive results and busted assumptions
- **Actionable Recommendations** — specific, data-backed actions for stakeholders

### Sample Report Excerpts

**California Housing** — "Median household income is the primary driver of housing values, significantly impacting affordability."

**Telco Churn** — "Understanding the reasons behind customer departures is essential, as they account for over a quarter of churn predictions."

**Delhivery Attrition** (868K rows, 232 features) — "Attendance recency (34.8%) and leave-without-pay patterns (17.1%) dominate attrition risk. All hand-crafted warning signals (financial_desperation, peer_exodus, attendance_sharp_drop) scored 0.0% importance — raw attendance days beat engineered alerts."

Full reports are saved to `{output_dir}/training_report.md`.

---

## Output Files

After a run completes, the output directory contains:

| File | Description |
|------|-------------|
| `training_progress.json` | Batch-by-batch metrics, best/worst agents, swarm lessons |
| `training_report.md` | Plain-English domain insight report (if `enable_report=true`) |
| `graph_memory.json` | Agent-feature-context knowledge graph (if `graph_memory=true`) |
| `evolution_memory.json` | Agent mutation history and performance trajectory |
| `config.json` | Full resolved configuration used for the run |
| `models/` | Saved agent checkpoints (LightGBM models + scaler + metadata) |
| `results.json` | Final evaluation metrics (AUC, R2, F1, accuracy, grade) |
| `benchmark_results.json` | Benchmark-specific results (when run via `run_comparison.py`) |

---

## Project Structure

```
swarm_pred_miro_fish/
|-- run_generic_batched.py       # Main entry point (CLI + Python API)
|-- api_server.py                # FastAPI server for web/API usage
|-- requirements.txt             # Python dependencies
|-- .env                         # OPENAI_API_KEY (not committed)
|
|-- pipeline/
|   |-- __init__.py
|   |-- ingest.py                # Data loading and encoding
|   |-- profiler.py              # Problem type detection
|   |-- target.py                # Target preprocessing
|   |-- advisor.py               # DataAdvisor transforms
|   |-- clusterer.py             # Feature clustering for agents
|   |-- splitter.py              # Train/val/test splitting
|   |-- batch_generator.py       # Batch generation
|   |-- agents.py                # Agent definitions, personas, memory
|   |-- trainer.py               # LightGBM training loop
|   |-- evaluator.py             # Metrics and grading
|   |-- evolution.py             # Agent mutation between batches
|   |-- feedback.py              # Post-batch analysis
|   |-- coordinator.py           # Batch loop orchestration
|   |-- orchestrator.py          # High-level pipeline control
|   |-- problem_detector.py      # Data quality checks
|   |-- safe_eval.py             # Sandboxed expression evaluation
|   |-- debate.py                # [MiroFish] Inter-agent debate
|   |-- dual_env.py              # [MiroFish] Dual-environment validation
|   |-- interrogation.py         # [MiroFish] Post-error interrogation
|   |-- graph_memory.py          # [MiroFish] Knowledge graph
|   |-- report_agent.py          # [MiroFish] Domain report generator
|
|-- benchmark/
|   |-- download_datasets.py     # Download HuggingFace datasets
|   |-- run_comparison.py        # A/B benchmark runner
|   |-- lgb_baseline.py          # Standalone LightGBM baseline
|   |-- datasets/                # Downloaded CSVs (gitignored)
|   |-- results/                 # Benchmark outputs and reports
```

---

## MiroFish Inspiration

These additions are inspired by [MiroFish](https://github.com/666ghj/MiroFish), a multi-agent social simulation platform. Key ideas adapted:

| MiroFish Concept | SwarmPred Adaptation |
|-----------------|---------------------|
| Dual-platform agent interactions (Twitter + Reddit) | **Inter-Agent Debate** — agents publish reasoning, LLM mediator reweights |
| Zep Cloud auto-extracted knowledge graphs | **Graph Memory** — NetworkX graph of agent-feature-context relationships |
| `interview_agents` tool | **Post-Error Interrogation** — LLM analyzes worst predictions per batch |
| Running agents on both platforms simultaneously | **Dual-Environment Validation** — normal vs perturbed data comparison |
| ReACT report generation with tool-calling | **Report Agent** — multi-step report with tool-queried data sources |

---

## Requirements

- Python 3.10+
- `OPENAI_API_KEY` environment variable (for LLM features; system works without it using rule-based fallbacks)

### Dependencies

```
numpy>=1.24.0
pandas>=2.0.0
scikit-learn>=1.3.0
lightgbm>=4.0.0
networkx>=3.1
openai>=1.0.0
scipy>=1.11.0
```

---

## License

MIT
