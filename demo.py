# -----------------------------------------------------------------------------
# zero_shot_demo.py
# Laboratory: Lab1, NLP Coursework
# Date: 2025-11-19
#
# This minimal script demonstrates how to perform zero-shot classification
# using the HuggingFace Transformers pipeline API. It loads the multilingual
# mDeBERTa-v3 XNLI model and evaluates a short example input against a set of
# candidate labels. The example illustrates the core mechanics of natural-
# language inference (NLI)-based zero-shot classification.
# -----------------------------------------------------------------------------

from transformers import pipeline

# -----------------------------------------------------------------------------
# Load zero-shot classification pipeline
# -----------------------------------------------------------------------------
# The pipeline performs natural language inference (NLI) by scoring how well
# the input text semantically entails each candidate label. The model
# "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli" is chosen because it:
#   - Supports multiple languages (XNLI benchmark)
#   - Provides robust general-purpose entailment scores
#   - Performs well for cross-lingual and low-resource scenarios
#
# This step downloads the model (if not already cached) and initializes
# the inference pipeline. By default, it runs on CPU unless GPU is available.
pipe = pipeline(
    task="zero-shot-classification",
    model="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
)

# -----------------------------------------------------------------------------
# Run zero-shot inference
# -----------------------------------------------------------------------------
# The pipeline computes an NLI-based compatibility score between the input
# sequence "test" and each candidate label ("good", "bad"). This enables
# classification without any task-specific training dataset.
#
# The output includes:
#   - labels: label names sorted by descending confidence
#   - scores: entailment probabilities for each label
#   - sequence: the input text
result = pipe("test", candidate_labels=["good", "bad"])

# Display the structured zero-shot prediction
print(result)
