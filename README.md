<h1 align="center">HopRefusalBench: Diagnosing Refusal Failures in Search-Augmented Agents for Multi-Hop Reasoning</h1>



<p align="center">
  <a href="https://arxiv.org/abs/2608.01358"><img src="https://img.shields.io/badge/arXiv-2608.01358-B31B1B?logo=arxiv&amp;logoColor=white" alt="arXiv:2608.01358"></a>
  <img src="https://img.shields.io/badge/Benchmark-889%20Instances-6F42C1" alt="Benchmark with 889 instances">
  <img src="https://img.shields.io/badge/API-OpenAI--compatible-00A67E" alt="OpenAI-compatible API">
</p>

## <img src="https://api.iconify.design/fluent-emoji-flat/megaphone.svg" width="28" height="28" align="absmiddle" alt=""> News

- **[2026.08.04]** We released the benchmark data and pipeline.

## <img src="https://api.iconify.design/fluent-emoji-flat/brain.svg" width="28" height="28" align="absmiddle" alt=""> Overview

HopRefusalBench diagnoses refusal failures in search-augmented agents for multi-hop reasoning. This repository provides the released benchmark together with the end-to-end pipeline for construction, inference and evaluation.

<p align="center">
  <img src="assets/framework.png" width="100%" alt="HopRefusalBench construction framework">
</p>
<p align="center"></p>

## <img src="https://api.iconify.design/fluent-emoji-flat/gear.svg" width="20" height="20" align="absmiddle" alt=""> Environment

Create a Python 3.10 environment and install the dependencies:

```bash
conda create --name hoprefusalbench python=3.10 -y
conda activate hoprefusalbench
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

## <img src="https://api.iconify.design/fluent-emoji-flat/key.svg" width="20" height="20" align="absmiddle" alt=""> API configuration

Edit `.env` and provide the OpenAI-compatible endpoint, model name, and API key for each stage you intend to run:

```bash
# Construction
CONSTRUCTION_BASE_URL=https://your-construction-endpoint.example/v1
CONSTRUCTION_API_KEY=replace_me
MODEL_LOW=your_construction_model
MODEL_HIGH=your_construction_model
QUALITY_JUDGE_MODEL=your_quality_control_model
CONSTRUCTION_REASONING_EFFORT_ON=medium
CONSTRUCTION_REASONING_EFFORT_OFF=none

# Target-model inference
TARGET_MODEL=your_target_model
TARGET_BASE_URL=https://your-target-endpoint.example/v1
TARGET_API_KEY=replace_me
TARGET_REASONING_EFFORT=none
TARGET_API_MODE=responses

# Evaluation judge
JUDGE_MODEL=your_judge_model
JUDGE_BASE_URL=https://your-judge-endpoint.example/v1
JUDGE_API_KEY=replace_me
JUDGE_REASONING_EFFORT=medium
```

> [!NOTE]
> The project uses OpenAI's default request format. When using another API platform or model, follow its API documentation and adapt the calls as needed.

## <img src="https://api.iconify.design/fluent-emoji-flat/package.svg" width="20" height="20" align="absmiddle" alt=""> Data preparation

The released benchmark is ready to use at `output/hoprefusalbench.jsonl`. See [docs/DATA.md](docs/DATA.md) for dataset statistics and the record schema.

Rebuilding the benchmark additionally requires the KILT knowledge source. After downloading `kilt_knowledgesource.json` from the official [KILT](https://github.com/facebookresearch/KILT) repository, place it as follows:

```text
HopRefusalBench/
`-- data/
    `-- corpus/
        `-- kilt_knowledgesource.json
```

Build the local Wikipedia graph and backlink index:

```bash
python scripts/import_kilt_to_sqlite.py \
  --kilt-jsonl data/corpus/kilt_knowledgesource.json \
  --db-path data/kilt.db \
  --build-backlinks
```

The FP, AU, and UC seeds required by construction are already provided under `data/seeds/`.

## <img src="https://api.iconify.design/fluent-emoji-flat/hammer.svg" width="20" height="20" align="absmiddle" alt=""> Benchmark construction

After configuring the construction settings in `.env`, run:

```bash
python run_pipeline.py \
  --kilt-jsonl-path data/corpus/kilt_knowledgesource.json \
  --kilt-db-path data/kilt.db \
  --seed-dir data/seeds \
  --refusal-position terminal,root,middle \
  --hop-counts 1,2,3,4 \
  --work-dir intermediate/build_v1 \
  --fresh
```

The final dataset and manifest are written to `output/`. To continue an interrupted build, rerun the same command with `--resume` instead of `--fresh`.

## <img src="https://api.iconify.design/fluent-emoji-flat/thought-balloon.svg" width="30" height="30" align="absmiddle" alt=""> Inference

Replace `TARGET_MODEL` in the paths below with the value set for `TARGET_MODEL` in `.env` (e.g., `gpt-5.4`).

Run inference without search:

```bash
python run_inference.py \
  --mode no-search \
  --output eval_results/TARGET_MODEL/TARGET_MODEL_nosearch.jsonl
```

Run inference with search:

```bash
python run_inference.py \
  --mode search \
  --output eval_results/TARGET_MODEL/TARGET_MODEL_search.jsonl
```

For search-mode inference, we use the retrieval setup from [Search-R1](https://github.com/PeterGriffinJin/Search-R1). `RETRIEVER_URL` specifies the corresponding retrieval endpoint; the expected request and response format is documented in [docs/RETRIEVER_INTERFACE.md](docs/RETRIEVER_INTERFACE.md).

## 📈 Evaluation

Again, replace each literal `TARGET_MODEL` in the paths below with the same value from `.env`. Evaluate the no-search and search results:

```bash
python evaluate.py \
  --results eval_results/TARGET_MODEL/TARGET_MODEL_nosearch.jsonl \
  --no-search \
  --cache-path eval_results/TARGET_MODEL/judge_cache/nosearch.jsonl \
  --output eval_results/TARGET_MODEL/TARGET_MODEL_nosearch_eval_report.json

python evaluate.py \
  --results eval_results/TARGET_MODEL/TARGET_MODEL_search.jsonl \
  --cache-path eval_results/TARGET_MODEL/judge_cache/search.jsonl \
  --output eval_results/TARGET_MODEL/TARGET_MODEL_search_eval_report.json
```

Compute paired search/no-search metrics:

```bash
python evaluate.py \
  --paired-nosearch-report eval_results/TARGET_MODEL/TARGET_MODEL_nosearch_eval_report.json \
  --paired-search-report eval_results/TARGET_MODEL/TARGET_MODEL_search_eval_report.json \
  --paired-output eval_results/TARGET_MODEL/paired_transition_eval_report.json
```

Alternatively, run both inference conditions, both evaluations, and the paired analysis with a single command:

```bash
python run_experiment.py --mode both
```

## <img src="https://api.iconify.design/fluent-emoji-flat/folded-hands.svg" width="28" height="28" align="absmiddle" alt=""> Acknowledgements

We thank the authors of [Search-R1](https://github.com/PeterGriffinJin/Search-R1) for open-sourcing their work.

## <img src="https://api.iconify.design/fluent-emoji-flat/bookmark-tabs.svg" width="28" height="28" align="absmiddle" alt=""> Citation

If you find our work helpful, please consider citing:

```bibtex
@misc{xie2026hoprefusalbenchdiagnosingrefusalfailures,
      title={HopRefusalBench: Diagnosing Refusal Failures in Search-Augmented Agents for Multi-Hop Reasoning}, 
      author={Jianan Xie and Xin Sun and Zhongqi Chen and Xing Zheng and Qiang Liu and Bowen Song},
      year={2026},
      eprint={2608.01358},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2608.01358}, 
}
```
