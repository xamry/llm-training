# LLM Training Project
A learning project to learn and validate understanding of LLM training, Evaluation, Fine-tuning etc.

## How I had setup this project (You don't need to do it)
uv init llm-training
cd llm-training\
uv python pin 3.13
uv add torch --index-url https://download.pytorch.org/whl/cpu
uv add numpy matplotlib tqdm jupyterlab ipykernel ipywidgets tiktoken datasets transformers
uv sync
uv run python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('Threads:', torch.get_num_threads())"
mkdir checkpoints

# Usage
## LLM training from scratch
### Train a model from scratch and save it
cd from_scratch
uv run python train.py  

(Trains the model and saved it in checkpoints/tiny-gpt folder. You can change different paframeters as experiments and train different models for comparison. Each time rename the tiny-gpt folder accordingly)  

### Evaluate a saved model
uv run python evaluate.py
(Reads model from checkpoints/tiny-gpt folder and evaluates training and validation loss)

uv run python evaluate.py --checkpoint tiny-gpt-experiment2 
(Reads model from checkpoints/tiny-gpt-experiment2 folder and evaluates training and validation loss)

### Generate text from the saved model
uv run python inference.py
(Reads model from checkpoints/tiny-gpt folder, asks for a prompt and generates text)

uv run python inference.py --checkpoint tiny-gpt-experiment2 
(Reads model from checkpoints/tiny-gpt-experiment2 folder, asks for a prompt and generates text)

Sample Inference prompts:
The history of
Science and technology
The United States

## 1. Experiment 1 (Baseline) (took less than a minute)
Training Text = First 2000 rows
BLOCK_SIZE = 64
BATCH_SIZE = 4
TRAINING_STEPS = 100
EMBEDDING_DIM = 64
TRANSFORMER_LAYERS = 2
ATTENTION_HEADS = 4
LEARNING_RATE = 0.0003
   
3.32M parameters
Initial loss 10.6649
Final loss 8.6415
The loss decreased by approximately 19%.
   
Inference Result: Mostly incoherent output.

## 2. Experiment 2 (took ~2 minutes)
Training Text = Entire WikiText-2 training split (2.4 million tokens)
BLOCK_SIZE = 64
BATCH_SIZE = 4
TRAINING_STEPS = 1000
EMBEDDING_DIM = 64
TRANSFORMER_LAYERS = 2
ATTENTION_HEADS = 4
LEARNING_RATE = 0.0003
   
3.32M parameters
Initial loss 8.7356
Final loss 6.92
The loss decreased by approximately 20.7%
3.32M parameters
   
Inference Result: Learned some language patterns, but generated repetitive text.

## 3. Experiment 3 (~26 minutes)
Training Text = Entire WikiText-2 training split (2.4 million tokens)
BLOCK_SIZE = 128
BATCH_SIZE = 4
TRAINING_STEPS = 5000
EMBEDDING_DIM = 128
TRANSFORMER_LAYERS = 4
ATTENTION_HEADS = 4
LEARNING_RATE = 0.0003
   
7.24M parameters
Initial loss 7.7524
Final loss 5.73
The loss decreased by approximately 17.2%

## 4. Experiment 4 (~ 70 minutes)
Training Text = Entire WikiText-2 training split (2.4 million tokens)
BLOCK_SIZE = 128
BATCH_SIZE = 4
TRAINING_STEPS = 7500
EMBEDDING_DIM = 128
TRANSFORMER_LAYERS = 4
ATTENTION_HEADS = 4
LEARNING_RATE = 0.0003
   
7.24M parameters
Initial loss 7.7524
Final loss 5.4748
The loss decreased by approximately 29.37   
Inference Result: Better grammatically correct sentences.

## 5. Experiment 5 (~  minutes)
Training Text = Entire WikiText-2 training split (2.4 million tokens)
BLOCK_SIZE = 128
BATCH_SIZE = 4
TRAINING_STEPS = 7500
EMBEDDING_DIM = 128
TRANSFORMER_LAYERS = 4
ATTENTION_HEADS = 4
LEARNING_RATE = 0.0001

   
7.24M parameters
Initial loss 
Final loss 
The loss decreased by approximately  
Inference Result: 

## 6. Evaluation (Measuring learning quality)
All parameters are same

Result from Experiment 1 checkpoint (Baseline)
-------------------------
Training loss:   8.8803
Validation loss: 8.8985

Result from Experiment 2 checkpoint
-------------------------
Training loss:   6.8863
Validation loss: 6.9506

Results from Experiment 3 checkpoint
-------------------------
Training loss:   5.5688
Validation loss: 5.8844

Results from Experiment 4 checkpoint
-------------------------
Training loss:   5.2875
Validation loss: 5.7266







