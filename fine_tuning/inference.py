# Generates text from a prompt using a saved fine-tuned model (DistilGPT2) from the checkpoints folder.

from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "checkpoints" / "distilgpt2-bi"

print("Loading fine-tuned model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH)

model.eval()

print("Model loaded successfully!")

prompts = [
    "In business intelligence, a dashboard is",
    "A data warehouse is",
    "Software testing is"
]

for prompt in prompts:

    inputs = tokenizer(prompt, return_tensors="pt")

    with torch.no_grad():
       output = model.generate(
            **inputs,
            max_new_tokens=50,
            do_sample=False,
            repetition_penalty=1.2,
            no_repeat_ngram_size=3,
            pad_token_id=tokenizer.eos_token_id
        )

    print("\nPrompt:", prompt)
    print("Generated:", tokenizer.decode(
        output[0],
        skip_special_tokens=True
    ))
