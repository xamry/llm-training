# Loads the instruction-tuned checkpoint and let you ask questions interactively.

from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


# Load instruction-tuned model

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "checkpoints" / "distilgpt2-bi-instruct"

print("Loading instruction-tuned model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH)

model.eval()

print("Model loaded successfully!")


# Ask questions

while True:

    question = input("\nEnter your question (or 'exit'): ")

    if question.strip().lower() == "exit":
        break

    # Use the same format used during training.
    prompt = (
        "### Instruction:\n"
        + question
        + "\n\n### Response:\n"
    )

    inputs = tokenizer(prompt, return_tensors="pt")

    with torch.no_grad():

        output = model.generate(
            **inputs,
            max_new_tokens=80,
            do_sample=False,
            repetition_penalty=1.2,
            no_repeat_ngram_size=3,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    # Extract only the generated response, not the prompt.
    generated_tokens = output[0][inputs["input_ids"].shape[1]:]

    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    print("\nResponse:")
    print(response)
