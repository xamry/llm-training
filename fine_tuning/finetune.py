# In this script, we'll load DistilGPT-2's pretrained weights and make small adjustments to them
#  using our BI and software engineering dataset from data/ folder.

# We'll use a straightforward PyTorch training loop, rather than introducing Hugging Face's Trainer abstraction just yet.
# This script performs 6 operations:
# 1. Load the pretrained model and tokenizer.
# 2. Read and tokenize our dataset.
# 3. Evaluate the model before training.
# 4. Fine-tune using a basic PyTorch loop.
# 5. Save the fine-tuned model
# 6. Evaluate again after fine-tuning

from pathlib import Path

import torch
import time
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModelForCausalLM


# Configuration
BASE_DIR = Path(__file__).resolve().parent
MODEL_NAME = "distilbert/distilgpt2"

MAX_LENGTH = 128
BATCH_SIZE = 2
EPOCHS = 3
LEARNING_RATE = 2e-5
SEED = 42

OUTPUT_DIR = BASE_DIR / "checkpoints" / "distilgpt2-bi"

torch.manual_seed(SEED)
start_time = time.perf_counter()


# 1. Load pretrained model and tokenizer

print("Loading pretrained model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
model.config.pad_token_id = tokenizer.pad_token_id
model.to("cpu")

print("Model loaded!")


# 2. Load and tokenize dataset

def load_dataset(file_path):

    texts = [
        line.strip()
        for line in file_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    if not texts:
        raise ValueError(f"No training text found in {file_path}")

    # Add an end-of-sequence marker to each paragraph.
    texts = [text + tokenizer.eos_token for text in texts]

    tokens = tokenizer(
        texts,
        max_length=MAX_LENGTH,
        truncation=True,
        padding="max_length",
        return_tensors="pt"
    )

    return TensorDataset(
        tokens["input_ids"],
        tokens["attention_mask"]
    )


train_data = load_dataset(BASE_DIR / "data" / "train.txt")
validation_data = load_dataset(BASE_DIR / "data" / "validation.txt")

train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True
)

validation_loader = DataLoader(
    validation_data,
    batch_size=BATCH_SIZE
)

print(f"Training examples: {len(train_data)}")
print(f"Validation examples: {len(validation_data)}")


# 3. Evaluate model

def evaluate(data_loader):

    model.eval()
    total_loss = 0

    with torch.no_grad():

        for input_ids, attention_mask in data_loader:

            # Ignore padding tokens during loss calculation.
            labels = input_ids.clone()
            labels[attention_mask == 0] = -100

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            total_loss += outputs.loss.item()

    return total_loss / len(data_loader)


print("\nBefore fine-tuning:")

initial_train_loss = evaluate(train_loader)
initial_val_loss = evaluate(validation_loader)

print(f"Training loss:   {initial_train_loss:.4f}")
print(f"Validation loss: {initial_val_loss:.4f}")


# 4. Fine-tune the model

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

print("\nStarting fine-tuning...")

for epoch in range(EPOCHS):

    model.train()
    total_loss = 0

    for input_ids, attention_mask in train_loader:

        labels = input_ids.clone()
        labels[attention_mask == 0] = -100

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs.loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    train_loss = total_loss / len(train_loader)
    val_loss = evaluate(validation_loader)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Training loss: {train_loss:.4f} | "
        f"Validation loss: {val_loss:.4f}"
    )


# 5. Save fine-tuned model

model.config.use_cache = True

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print(f"\nModel saved to: {OUTPUT_DIR}")


# 6. Final evaluation

print("\nAfter fine-tuning:")

final_train_loss = evaluate(train_loader)
final_val_loss = evaluate(validation_loader)

print(f"Training loss:   {final_train_loss:.4f}")
print(f"Validation loss: {final_val_loss:.4f}")

# Print the time taken
end_time = time.perf_counter()
elapsed_seconds = end_time - start_time
minutes, seconds = divmod(int(elapsed_seconds), 60)
print(f"\nFine-tuning time: {minutes} minutes, {seconds} seconds")

print("\nFine-tuning complete!")
