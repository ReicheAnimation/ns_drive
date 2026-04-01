# Driving Knowledge Pipeline

This folder contains code to build case-level structured propositions from action-only driving CoT data using MiniMax models through the Anthropic-compatible API.

## Architecture

There are now two entry points:

- `openai_proposition_pipeline.py`
  - Simple baseline pipeline for concept extraction + proposition mapping.
- `skill_harness_pipeline.py`
  - Full 8-skill harness pipeline.

The harness defines these skills:

1. `SampleNormalizerSkill`
2. `DrivingConceptExtractorSkill` (optional in fast mode)
3. `PropositionAttributionSkill`
4. `DecisionGrounderSkill` (available, but harness defaults to deterministic mapping for speed)
5. `ChainFormalizerSkill` (available, but harness defaults to deterministic chaining for speed)
6. `RuleDeduplicatorSkill`
7. `CatalogExtensionRecommenderSkill`
8. `QualityAuditorSkill` (optional in fast mode)

Business rule for final decision rules:

- `if` must contain only `scene` propositions
- `via` is the place for `bridge` propositions
- `then` must be a `decision` proposition

Knowledge-base split rule:

- `avoid_collision`, `least_likely_incident`, and `safest_action` are exported as three independent knowledge bases
- proposition attribution still shares the same catalog / variable set
- validation and rule deduplication are performed only within each question-template knowledge base

Skill modules live in `driving_knowledge_pipeline/skills/`.

## Files

- `proposition_catalog_v1.json`
  - Controlled proposition catalog (scene / bridge / decision).
- `openai_proposition_pipeline.py`
  - Two-stage pipeline:
    1. extract driving concepts from reasoning text
    2. map concepts to catalog propositions
- `skill_harness_pipeline.py`
  - Full train pipeline with 8 skills and aggregated outputs
- `skills/`
  - Individual skill implementations
- `core/`
  - Shared helpers and MiniMax JSON client

## Input

By default, the script reads and processes only:

- `drivelmmo1/DriveLMMo1_TRAIN_action_only.json`

The script automatically normalizes train/test formats:

- train: parses reasoning + final answer from `answer`
- test: uses `steps` + `final_answer` (only when `--include-test` is enabled)

## Output

- `driving_knowledge_pipeline/train_case_propositions.json` (default)
- `driving_knowledge_pipeline/test_case_propositions.json` (optional, with `--include-test`)
- `driving_knowledge_pipeline/train_skill_cases.json`
- `driving_knowledge_pipeline/train_canonical_rules.json`
- `driving_knowledge_pipeline/catalog_extension_suggestions.json`
- `driving_knowledge_pipeline/train_harness_summary.json`
- `driving_knowledge_pipeline/processed_sample_ids.json`
- `driving_knowledge_pipeline/knowledge_bases/avoid_collision_cases.json`
- `driving_knowledge_pipeline/knowledge_bases/avoid_collision_rules.json`
- `driving_knowledge_pipeline/knowledge_bases/least_likely_incident_cases.json`
- `driving_knowledge_pipeline/knowledge_bases/least_likely_incident_rules.json`
- `driving_knowledge_pipeline/knowledge_bases/safest_action_cases.json`
- `driving_knowledge_pipeline/knowledge_bases/safest_action_rules.json`

Each case contains proposition entries with:

- `name`: proposition name from catalog
- `explanation`: natural language explanation for that sample
- `evidence`: short supporting text
- `confidence`: mapping confidence

And one decision proposition:

- `decision_proposition.name`
- `decision_proposition.explanation`

## Setup

Install dependencies:

```bash
pip install anthropic
```

Set API key:

```bash
set MINIMAX_API_KEY=your_key_here
```

## Run

Run train-only pipeline (default):

```bash
python driving_knowledge_pipeline/openai_proposition_pipeline.py
```

Run the full 8-skill harness:

```bash
python driving_knowledge_pipeline/skill_harness_pipeline.py
```

Low-token fast mode (default behavior):

- skip LLM concept extractor unless `--use-concept-extractor` is set
- skip LLM auditor unless `--enable-audit` is set
- use deterministic decision grounding and chain construction
- checkpoint every `--checkpoint-every` samples

Dynamic proposition injection (controlled):

- enabled with `--enable-dynamic-propositions`
- in current concurrent mode, new propositions are collected as candidates (frozen-catalog suggestion mode)
- candidates are attached to case outputs and summary statistics
- only allows `scene` / `bridge` candidate types
- caps are still passed to mapper context: `--max-scene-props` and `--max-bridge-props` (default 64 each)
- decision propositions are never auto-added

Concurrency (Plan A):

- controlled by `--workers` (default `4`)
- samples are processed in parallel against a frozen catalog snapshot
- rule dedup and catalog-extension remain post-aggregation

Quick smoke test on small subset:

```bash
python driving_knowledge_pipeline/openai_proposition_pipeline.py --max-train-samples 30
```

Harness smoke test:

```bash
python driving_knowledge_pipeline/skill_harness_pipeline.py --num-samples 10
```

Optional custom per-template knowledge-base output directory:

```bash
python driving_knowledge_pipeline/skill_harness_pipeline.py --num-samples 10 --kb-output-dir driving_knowledge_pipeline/knowledge_bases
```

`skill_harness_pipeline.py` supports both:

- `--num-samples`: recommended, clearer name for actual formalized sample count
- `--max-train-samples`: legacy-compatible alias
- `--processed-ids-file`: path to the JSON file storing already processed sample ids

Optional model override:

```bash
python driving_knowledge_pipeline/openai_proposition_pipeline.py --model MiniMax-M2.7
```

If you also want to process test split:

```bash
python driving_knowledge_pipeline/openai_proposition_pipeline.py --include-test --max-test-samples 10
```

## Resume Behavior

The harness stores processed sample ids in:

- `driving_knowledge_pipeline/processed_sample_ids.json`

Each time a sample is successfully formalized:

- its `sample_id` is appended to the processed-id file
- the case output checkpoint is refreshed

When the pipeline starts again, it skips any sample whose id is already recorded there.

The summary file also reports:

- `processed_this_run`: newly formalized samples in the current run
- `skipped_processed_samples`: samples skipped because they were already processed before
