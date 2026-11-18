# LLM sentiment agreement pilot

The dataset card says sentiment and emotion are populated for all 61,752 corpus
articles. The 5,273 annotated articles are selected for theme/KG coverage, not
necessarily human sentiment annotation. Establish the original sentiment model,
input fields, and truncation/chunking policy before claiming a matched replication.
FinBERT is an optional reference model; it is not required to call the LLM.

This pilot scores article-level sentiment, matching the existing three-column
feature format. It does not infer ticker-specific sentiment or predict returns.
LLM-generated scores are subjective distributions, not calibrated probabilities.

## Run from the repository root

Install the separate optional dependencies:

```bash
pip install -r requirements-llm.txt
```

The command below resolves the current dataset commit from Hugging Face and
passes it to the sampler, which records it in sample_metadata.json. Choose a
structured-output-capable OpenAI model available to your API account. Prefer a
model snapshot for reproducibility. Set OPENAI_API_KEY privately in your environment.
Do not put your key in source code, notebooks, or shared output.

```bash
revision=$(python -c 'from huggingface_hub import HfApi; print(HfApi().dataset_info("MannSingh/financial-news-theme-kg").sha)') &&
python src/experiments/llm_sentiment.py prepare --revision "$revision" --n 200 --dev 20
python src/experiments/llm_sentiment.py score --input results/llm_sentiment_pilot/development.jsonl --output results/llm_sentiment_pilot/development_predictions.jsonl --model MODEL_SNAPSHOT
python src/experiments/llm_sentiment.py evaluate --input results/llm_sentiment_pilot/development.jsonl --predictions results/llm_sentiment_pilot/development_predictions.jsonl --output results/llm_sentiment_pilot/development_metrics.json
```

Review the 20 development articles, settle the scoring definition and prompt,
then freeze the prompt and model before running evaluation:

```bash
python src/experiments/llm_sentiment.py score --input results/llm_sentiment_pilot/evaluation.jsonl --output results/llm_sentiment_pilot/evaluation_predictions.jsonl --model MODEL_SNAPSHOT
python src/experiments/llm_sentiment.py evaluate --input results/llm_sentiment_pilot/evaluation.jsonl --predictions results/llm_sentiment_pilot/evaluation_predictions.jsonl --output results/llm_sentiment_pilot/evaluation_metrics.json
```

Sampling is seeded random sampling after exact body deduplication and validation.
It preserves class prevalence in expectation; inspect class counts. Rare classes
may require a separate stratified diagnostic sample, whose aggregate agreement
should not be reported as population agreement. Hold the evaluation sample out
of prompt development. Existing scores never enter API requests.

Each successful request is saved immediately. Rerun the same command to resume.
Changed prompts/models or changed article text require a new prediction file.
Invalid distributions or refusals stop the run; do not silently discard failures.
Articles exceeding the character guard stop before requests: inspect their token
length against the selected model's context limit, then raise the guard if valid.
No automatic truncation is applied. API usage is recorded for estimating full-run
cost using the chosen model's current prices. No cost estimate is assumed here.

Report label agreement with its bootstrap interval, macro-F1, Cohen's kappa,
confusion matrix, per-class score MAE, and correlation of positive-minus-negative
scores. F1 here is relative to existing labels, not human truth. Compare agreement
to the majority-reference baseline and inspect disagreements. A small blinded
human review of both random cases and disagreements can reveal which source is
more defensible; report the different review sampling methods separately.

High agreement alone does not demonstrate better stock prediction. Next compare
existing features, LLM features, and no sentiment using identical stock samples,
chronological splits, feature aggregation, model settings, and random seeds.
Do not treat a dataset split named `train` as a valid time split. Historical news
may have appeared in LLM pretraining; text-only prompts reduce future-information
use but cannot guarantee absence of contamination. Disclose this limitation.

Scale to the full corpus only after inspecting pilot quality, stability, and cost.
This is LLM inference/annotation, not fine-tuning; the downstream stock model is
what gets trained. The current script deliberately prepares only the annotated
pilot; full-corpus production processing is a subsequent step. Emotion can follow
using the existing seven-label schema as a separate evaluation.

Sources:
- https://huggingface.co/datasets/MannSingh/financial-news-theme-kg
- https://developers.openai.com/api/docs/guides/structured-outputs
