# Trains a model on WikiText-2 dataset(https://huggingface.co/datasets/Salesforce/wikitext). 
# Our model will start with random weights. 
# We're training it from scratch, not fine-tuning an existing GPT-2.

# This program: 
# Uses Hugging Face Datasets to download text.
# Uses  GPT-2 tokenizer to convert text into tokens.
# Uses Hugging Face Transformers to provide the GPT architecture. (we're not using GPT models) 
# Uses PyTorch to train the model.

from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel

# Settings
BLOCK_SIZE = 128    # Context window size (the number of tokens the model sees at once)
BATCH_SIZE = 4  #Batch size (the number of sequences processed in parallel during training)
TRAINING_STEPS = 7500   # Number of training iterations (the number of times the model will update its weights based on the training data)

#Embedding dimension (the size of the embedding vector for each token)
EMBEDDING_DIM = 128 

#Number of transformer layers (the depth of the model). 
# Each layer takes the representations from the previous layer, 
# processes them using attention and feed-forward networks, and produces updated representations.
TRANSFORMER_LAYERS = 4

# Number of attention heads (the number of parallel attention mechanisms in each transformer layer).
ATTENTION_HEADS = 4

# Learning Rate, controls how big a step the model takes when adjusting its weights during training.
# Too high: the model may overshoot good solutions and training can become unstable.
# Too low: learning may be very slow.
# A suitable value: the model gradually improves its predictions.
LEARNING_RATE = 0.0001

torch.manual_seed(42)

# Step 1. Load a small text dataset
print("Step 1:Loading dataset...")
dataset = load_dataset(
    "Salesforce/wikitext",
    "wikitext-2-raw-v1",
    split="train"
)

text = "\n".join(dataset["text"])   # Entire text from the dataset

# 2. Convert text into token IDs
print("Step 2: Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")  

token_ids = tokenizer(
    text,
    return_tensors="pt"
).input_ids[0]

print("Number of tokens:", len(token_ids))

# 3. Initializing a small GPT model with random weights
print("Step 3:Initializing model with random weights...")

config = GPT2Config(
    vocab_size=len(tokenizer),
    n_positions=BLOCK_SIZE,
    n_embd=EMBEDDING_DIM,   
    n_layer=TRANSFORMER_LAYERS, 
    n_head=ATTENTION_HEADS
)

model = GPT2LMHeadModel(config)

print("Model parameters:", sum(p.numel() for p in model.parameters()))

# Step 4. Train the model
print("Step 4: Training the model...")
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

model.train()

print("\nStarting training...")

for step in range(TRAINING_STEPS):

    # Select a random sequence from the dataset
    starts = torch.randint(
        0,
        len(token_ids) - BLOCK_SIZE - 1,
        (BATCH_SIZE,)
    )

    x = torch.stack([
        token_ids[i:i + BLOCK_SIZE]
        for i in starts
    ])

    # Train the model to predict the next token
    outputs = model(input_ids=x, labels=x)
    loss = outputs.loss

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (step + 1) % 100 == 0:
        print(f"Step {step + 1}/{TRAINING_STEPS}, Loss: {loss.item():.4f}")

# Step 5. Save our trained model
print("Step 5: Saving the trained model...")
BASE_DIR = Path(__file__).resolve().parent
checkpoint_dir = Path( BASE_DIR / "checkpoints" / "tiny-gpt")
checkpoint_dir.mkdir(parents=True, exist_ok=True)

model.config.save_pretrained(checkpoint_dir)
tokenizer.save_pretrained(checkpoint_dir)
torch.save(model.state_dict(), checkpoint_dir / "model.pt")

print("\nModel saved successfully, Training complete!")
