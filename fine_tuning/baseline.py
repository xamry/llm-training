# Loads a pretrained model (DistilGPT2) and generates text based on a few prompts. 
# This script demonstrates how to use a pretrained model for text generation without fine-tuning.
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "distilbert/distilgpt2"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Loading pretrained model...")
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

device = torch.device("cpu")
model.to(device)
model.eval()

print("Model loaded successfully!")

prompts = [
    "In business intelligence, a dashboard is",
    "A data warehouse is",
    "Software testing is"
]

for prompt in prompts:
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        output = model.generate(
        **inputs,
        max_new_tokens=50,
        do_sample=False,
        repetition_penalty=1.2,
        no_repeat_ngram_size=3,
        pad_token_id=tokenizer.eos_token_id
        )

    generated_text = tokenizer.decode(
        output[0],
        skip_special_tokens=True
    )

    print("\nPrompt:", prompt)
    print("Generated:", generated_text)
