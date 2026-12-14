# Driving knowledge pipeline

Run `bash run_pipeline.sh annotate` from the repository root. See the [training guide](../README.md) for inputs and provider configuration. The main entry point is skill_harness_pipeline.py. Use prepare.py to assign whole scenes before annotation. Only the training partition can extend the seed catalog.

The older openai_proposition_pipeline.py is a separate experiment. Keep its outputs separate from the scene-split training run. The standalone MiniMax demo uses the optional anthropic package and reads MINIMAX_API_KEY and MINIMAX_BASE_URL from the environment.
