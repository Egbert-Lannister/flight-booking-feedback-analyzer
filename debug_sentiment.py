# -----------------------------------------------------------------------------
# debug_sentiment.py
# Laboratory: Lab1, NLP Coursework
# Date: 2025-11-19
#
# This script is a diagnostic utility for inspecting and debugging the behavior
# of the aspect-level sentiment analysis pipeline. It exposes internal model
# probabilities, fusion logic, and label decisions in order to better
# understand potential misclassifications or calibration issues, especially
# when combining models designed for different languages (e.g., English vs.
# Chinese).
# -----------------------------------------------------------------------------

# 诊断情感分析问题 / Sentiment analysis debugging

from sentiment import (
    _xf_prob,           # Internal helper: Transformer-based sentiment probability
    _snownlp_prob,      # Internal helper: SnowNLP sentiment probability (Chinese-focused)
    overall_sentiment_detail,
    _label_from_prob,   # Internal helper: map probability to discrete label
    NEU_LOW,            # Lower bound of neutral region
    NEU_HIGH,           # Upper bound of neutral region
    W_XF,               # Weight for Transformer model
    W_SNOW              # Weight for SnowNLP model
)
from aspects import detect_aspects, ASPECT_KEYWORDS

# -----------------------------------------------------------------------------
# Test input configuration
# -----------------------------------------------------------------------------
# The test text is chosen to reflect a negative opinion about price, which
# should intuitively be mapped to the PRICE_TRANSPARENCY aspect and a
# negative sentiment label.
test_text = "The ticket price was much higher than expected."

print("=" * 60)
print(f"测试文本: {test_text}")
print("=" * 60)

# -----------------------------------------------------------------------------
# 1. Aspect detection
# -----------------------------------------------------------------------------
# Run the aspect detection pipeline to see which aspects are triggered by
# the given text. This step helps verify that price-related complaints are
# correctly assigned to PRICE_TRANSPARENCY.
aspects = detect_aspects(test_text)
print(f"\n识别的方面: {aspects}")

# -----------------------------------------------------------------------------
# 2. Retrieve aspect-specific keywords for PRICE_TRANSPARENCY
# -----------------------------------------------------------------------------
# These keywords are used in both lexicon-based aspect detection and as
# bonus features for the zero-shot classifier.
price_kws = ASPECT_KEYWORDS.get("PRICE_TRANSPARENCY", [])
print(f"\nPRICE_TRANSPARENCY 关键词: {price_kws}")

# -----------------------------------------------------------------------------
# 3. Check keyword hits in the test text
# -----------------------------------------------------------------------------
# This is a simple substring check for debugging. The production system uses
# more robust CJK-safe matching, but here we only need to see which raw
# tokens are present in the lowercased text.
text_lower = test_text.lower()
matched_kws = [kw for kw in price_kws if kw.lower() in text_lower]
print(f"命中的关键词: {matched_kws}")

# -----------------------------------------------------------------------------
# 4. Sentiment analysis – Transformer-based model
# -----------------------------------------------------------------------------
# _xf_prob returns a probability in [0, 1] representing positive sentiment
# intensity according to a DistilBERT-style English Transformer model.
p_xf = _xf_prob(test_text)
print(f"\n--- Transformer 模型分析 ---")
print(f"Transformer (DistilBERT) 概率: {p_xf:.4f}")

# -----------------------------------------------------------------------------
# 5. Sentiment analysis – SnowNLP (Chinese-focused)
# -----------------------------------------------------------------------------
# SnowNLP is optimized for Chinese text. Its behavior on English may be
# unreliable, which is precisely what this diagnostic script is intended
# to reveal when used on English test cases.
p_snow = _snownlp_prob(test_text)
print(f"\n--- SnowNLP 分析 ---")
print(f"SnowNLP 概率: {p_snow:.4f}")

# -----------------------------------------------------------------------------
# 6. Weighted fusion of model probabilities
# -----------------------------------------------------------------------------
# The final sentiment probability used by the system is a linear combination
# of the Transformer and SnowNLP outputs:
#     p_final = W_XF * p_xf + W_SNOW * p_snow
# This section explicitly prints the weights and the resulting fused score,
# so we can inspect how much influence each component has.
p_final = W_XF * p_xf + W_SNOW * p_snow
print(f"\n--- 加权融合 ---")
print(f"权重: Transformer={W_XF}, SnowNLP={W_SNOW}")
print(f"最终概率: {W_XF} * {p_xf:.4f} + {W_SNOW} * {p_snow:.4f} = {p_final:.4f}")

# -----------------------------------------------------------------------------
# 7. Label decision based on fused probability
# -----------------------------------------------------------------------------
# The system defines a neutral interval [NEU_LOW, NEU_HIGH]. Scores below
# NEU_LOW are mapped to 'negative', above NEU_HIGH to 'positive', and scores
# inside the interval to 'neutral'.
label = _label_from_prob(p_final)
print(f"\n--- 标签判定 ---")
print(f"中性区间: [{NEU_LOW}, {NEU_HIGH}]")
print(f"最终概率: {p_final:.4f}")
print(f"判定标签: {label}")

if p_final < NEU_LOW:
    print(f"  -> {p_final:.4f} < {NEU_LOW} (负面阈值) => negative")
elif p_final > NEU_HIGH:
    print(f"  -> {p_final:.4f} > {NEU_HIGH} (正面阈值) => positive")
else:
    print(f"  -> {NEU_LOW} <= {p_final:.4f} <= {NEU_HIGH} => neutral")

# -----------------------------------------------------------------------------
# 8. Full pipeline sentiment analysis
# -----------------------------------------------------------------------------
# overall_sentiment_detail runs the public sentiment API used in the main
# system. Comparing its result with the manual fusion above helps ensure
# consistency, and may reveal additional post-processing steps.
label_full, score_full, engine = overall_sentiment_detail(test_text)
print(f"\n--- 完整分析结果 ---")
print(f"标签: {label_full}, 分数: {score_full:.4f}, 引擎: {engine}")

print("\n" + "=" * 60)
print("问题诊断:")
print("=" * 60)

# -----------------------------------------------------------------------------
# Diagnostic notes and recommendations
# -----------------------------------------------------------------------------
# These printed notes summarize key potential issues and provide guidance on
# how to adapt the system for multilingual scenarios.
print(f"如果 SnowNLP 分数过高（>0.5），会拉高最终分数到中性区间")
print(f"SnowNLP 对英文文本的情感分析准确性较差（它主要是为中文设计的）")
print(f"建议: 降低 SnowNLP 权重或在英文文本时禁用 SnowNLP")
