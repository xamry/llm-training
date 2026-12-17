# Generates text from a prompt using the model passed as a parameter
# The path of checkpoint from where model is to be downloaded can be passed as argument --checkpoint

import torch
from pathlib import Path
import argparse
from transformers import GPT2Config, GPT2LMHeadModel, AutoTokenizer

# 1. Load the saved model configuration and tokenizer
BASE_DIR = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument(
    "--checkpoint",
    default="tiny-gpt",
    help="Name of the checkpoint folder"
)
args = parser.parse_args()
CHECKPOINT_DIR = BASE_DIR / "checkpoints" / args.checkpoint

print("Loading trained model...")

tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT_DIR)

config = GPT2Config.from_pretrained(CHECKPOINT_DIR)

# 2. Create the model architecture
model = GPT2LMHeadModel(config)

# 3. Restore our trained weights
state_dict = torch.load(
    f"{CHECKPOINT_DIR}/model.pt",
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(state_dict)
model.eval()

print("Model loaded successfully!")

# 4. Get a prompt
prompt = input("\nEnter your prompt: ")

# 5. Convert prompt into token IDs
input_ids = tokenizer(
    prompt,
    return_tensors="pt"
).input_ids

# 6. Generate text
print("\nGenerating text...")

with torch.no_grad():
    output = model.generate(
        input_ids,
        max_new_tokens=50,
        do_sample=True,
        temperature=0.8,
        pad_token_id=tokenizer.eos_token_id
    )

# 7. Display generated text
generated_text = tokenizer.decode(
    output[0],
    skip_special_tokens=True
)

print("\nGenerated text:")
print(generated_text)
