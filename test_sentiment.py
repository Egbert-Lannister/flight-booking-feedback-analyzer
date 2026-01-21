import os
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["TRANSFORMERS_NO_FLAX"] = "1"

from transformers import pipeline

print("Loading Chinese model...")
zh = pipeline("sentiment-analysis", model="models/zh")
print(zh("服务很差"))

print("Loading English model...")
en = pipeline("sentiment-analysis", model="models/en")
print(en("The service was terrible"))
