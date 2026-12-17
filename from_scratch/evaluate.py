# Measures Learning quality by comparing validation loss with training loss

# The path of checkpoint from where model is to be downloaded can be passed as argument --checkpoint


# We want to test our model on text it hasn't trained on (validation dataset), 
# so that it doesn't merely memorize, it can generalize

# Training loss decreases ->	Model is learning training data
# Validation loss decreases	-> Model is learning patterns that generalize
# Training loss decreases, validation loss increases ->	Possible overfitting
# Both remain high	-> Possible insufficient training or model capacity


import torch
from datasets import load_dataset
from transformers import GPT2Config, GPT2LMHeadModel, AutoTokenizer
from pathlib import Path
import argparse

# Settings
BASE_DIR = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument(
    "--checkpoint",
    default="tiny-gpt",
    help="Name of the checkpoint folder"
)
args = parser.parse_args()
CHECKPOINT_DIR = BASE_DIR / "checkpoints" / args.checkpoint
BLOCK_SIZE = 128
BATCH_SIZE = 4
EVAL_BATCHES = 50

# 1. Load model and tokenizer
print("Loading trained model...")

tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT_DIR)
config = GPT2Config.from_pretrained(CHECKPOINT_DIR)
BLOCK_SIZE = config.n_positions

model = GPT2LMHeadModel(config)

state_dict = torch.load(
    f"{CHECKPOINT_DIR}/model.pt",
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(state_dict)
model.eval()

# 2. Load datasets
print("Loading datasets...")

dataset = load_dataset(
    "Salesforce/wikitext",
    "wikitext-2-raw-v1"
)

train_text = "\n".join(dataset["train"]["text"])
validation_text = "\n".join(dataset["validation"]["text"])

train_ids = tokenizer(
    train_text,
    return_tensors="pt"
).input_ids[0]

validation_ids = tokenizer(
    validation_text,
    return_tensors="pt"
).input_ids[0]


# 3. Get a batch of sequences
def get_batch(data, generator):
    ix = torch.randint(
        len(data) - BLOCK_SIZE,
        (BATCH_SIZE,),
        generator=generator
    )

    x = torch.stack([
        data[i:i + BLOCK_SIZE] for i in ix
    ])

    return x


# 4. Evaluate model performance
@torch.no_grad()
def evaluate(data, generator):
    model.eval()
    losses = []

    for _ in range(EVAL_BATCHES):
        x = get_batch(data, generator)

        outputs = model(
            input_ids=x,
            labels=x
        )

        losses.append(outputs.loss.item())

    return sum(losses) / len(losses)


# 5. Calculate training and validation loss
print("\nEvaluating model...")

# Make evaluation reproducible by fixing the random seed independently for training and validation batches
train_generator = torch.Generator().manual_seed(42)
val_generator = torch.Generator().manual_seed(43)

train_loss = evaluate(train_ids, train_generator)
validation_loss = evaluate(validation_ids, val_generator)

print("\nResults")
print("-------------------------")
print(f"Training loss:   {train_loss:.4f}")
print(f"Validation loss: {validation_loss:.4f}")
print("-------------------------")

