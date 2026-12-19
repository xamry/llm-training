# Fine-tuning a domain-adapted model on instruction-response pairs.
# We use a fine-tuned DistilGPT2 model as the base and further fine-tune it on a small instruction dataset.

import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModelForCausalLM


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "checkpoints" / "distilgpt2-bi"
OUTPUT_DIR = BASE_DIR / "checkpoints" / "distilgpt2-bi-instruct"

TRAIN_FILE = BASE_DIR / "instruction_data" / "train.jsonl"
VALIDATION_FILE = BASE_DIR / "instruction_data" / "validation.jsonl"

MAX_LENGTH = 128
BATCH_SIZE = 2
EPOCHS = 3
LEARNING_RATE = 2e-5

torch.manual_seed(42)


# --------------------------------------------------
# 1. Load model and tokenizer
# --------------------------------------------------

print("Loading domain-adapted model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(MODEL_PATH)

model.config.pad_token_id = tokenizer.pad_token_id
model.config.use_cache = False

print("Model loaded!")


# --------------------------------------------------
# 2. Prepare instruction dataset
# --------------------------------------------------

def load_dataset(file_path):

    examples = []

    with open(file_path, encoding="utf-8") as file:

        for line in file:
            line = line.strip()
            # Skip empty lines
            if not line:
                continue
            item = json.loads(line)

            # Format the instruction and response.
            prompt = (
                "### Instruction:\n"
                + item["instruction"]
                + "\n\n### Response:\n"
            )

            # Convert both parts into token IDs.
            prompt_ids = tokenizer(
                prompt,
                add_special_tokens=False
            )["input_ids"]

            response_ids = tokenizer(
                item["response"],
                add_special_tokens=False
            )["input_ids"]

            # Reserve one position for the end-of-sequence token.
            if len(prompt_ids) >= MAX_LENGTH:
                raise ValueError("Instruction exceeds maximum length.")

            response_ids = response_ids[
                :MAX_LENGTH - len(prompt_ids) - 1
            ]

            if not response_ids:
                raise ValueError("Response is empty after tokenization.")

            # Combine instruction and response.
            input_ids = (
                prompt_ids
                + response_ids
                + [tokenizer.eos_token_id]
            )

            # Ignore instruction tokens during loss calculation.
            labels = (
                [-100] * len(prompt_ids)
                + response_ids
                + [tokenizer.eos_token_id]
            )

            # Pad the sequence to MAX_LENGTH.
            padding_length = MAX_LENGTH - len(input_ids)

            input_ids += [tokenizer.pad_token_id] * padding_length
            labels += [-100] * padding_length

            attention_mask = (
                [1] * (MAX_LENGTH - padding_length)
                + [0] * padding_length
            )

            examples.append((
                input_ids,
                attention_mask,
                labels
            ))

    if not examples:
        raise ValueError(f"No examples found in {file_path}")

    # Convert examples into PyTorch tensors.
    input_ids = torch.tensor([x[0] for x in examples])
    attention_mask = torch.tensor([x[1] for x in examples])
    labels = torch.tensor([x[2] for x in examples])

    return TensorDataset(input_ids, attention_mask, labels)


print("Loading datasets...")

train_data = load_dataset(TRAIN_FILE)
validation_data = load_dataset(VALIDATION_FILE)

train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True
)

train_eval_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE
)

validation_loader = DataLoader(
    validation_data,
    batch_size=BATCH_SIZE
)

print(f"Training examples: {len(train_data)}")
print(f"Validation examples: {len(validation_data)}")


# --------------------------------------------------
# 3. Evaluation
# --------------------------------------------------

def evaluate(data_loader):

    model.eval()
    total_loss = 0

    with torch.no_grad():

        for input_ids, attention_mask, labels in data_loader:

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            total_loss += outputs.loss.item()

    return total_loss / len(data_loader)


print("\nBefore instruction fine-tuning:")

initial_train_loss = evaluate(train_eval_loader)
initial_val_loss = evaluate(validation_loader)

print(f"Training loss:   {initial_train_loss:.4f}")
print(f"Validation loss: {initial_val_loss:.4f}")


# --------------------------------------------------
# 4. Instruction fine-tuning
# --------------------------------------------------

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

print("\nStarting instruction fine-tuning...")

start_time = time.perf_counter()

for epoch in range(EPOCHS):

    model.train()
    total_loss = 0

    for input_ids, attention_mask, labels in train_loader:

        optimizer.zero_grad()

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs.loss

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

elapsed_seconds = time.perf_counter() - start_time

print(f"\nFine-tuning time: {elapsed_seconds:.1f} seconds")


# --------------------------------------------------
# 5. Save instruction-tuned model
# --------------------------------------------------

model.config.use_cache = True

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print(f"\nModel saved to: {OUTPUT_DIR}")


print("\nInstruction fine-tuning complete!")
