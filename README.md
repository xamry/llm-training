# Practical LLM Training and Fine-Tuning
A hands-on exploration of Large Language Model training and customization using PyTorch and Hugging Face Transformers.

Covers training GPT-style models from random initialization, evaluating model performance, domain adaptation, and instruction fine-tuning of pretrained language models.

The project focuses on understanding the underlying concepts through practical experiments using CPU-based hardware, with an emphasis on reproducibility, experimentation and learning.

## Experiments completed and key learning
GPT-2 from scratch: Model initialization and training loops
Training evaluation: Training loss versus validation loss
Training duration: Effect of additional training
Learning-rate experiment: Effect of optimizer configuration
Domain adaptation: Fine-tuning on specialized text
Instruction fine-tuning: Instruction-response training and prompt masking

## Environment
- Windows 11
- Python 3.13
- PyTorch (CPU)
- Intel Core Ultra 5
- 16 GB RAM
- Hugging Face Transformers

## Limitations
- Small training datasets.
- Small models.
- CPU-based training.
- Limited instruction-following capability.
- Not intended for production use.


## How did I setup this project (You don't need to do it)
uv init llm-training
cd llm-training\
uv python pin 3.13
uv add torch --index-url https://download.pytorch.org/whl/cpu
uv add numpy matplotlib tqdm jupyterlab ipykernel ipywidgets tiktoken datasets transformers
uv sync
uv run python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('Threads:', torch.get_num_threads())"
mkdir checkpoints

## Usage
### LLM training from scratch
#### Train a model from scratch and save it
cd from_scratch
uv run python train.py  

(Trains the model and saved it in checkpoints/tiny-gpt folder. You can change different paframeters as experiments and train different models for comparison. Each time rename the tiny-gpt folder accordingly)  

#### Evaluate a saved model
uv run python evaluate.py
(Reads model from checkpoints/tiny-gpt folder and evaluates training and validation loss)

uv run python evaluate.py --checkpoint tiny-gpt-experiment2 
(Reads model from checkpoints/tiny-gpt-experiment2 folder and evaluates training and validation loss)

#### Generate text from the saved model
uv run python inference.py
(Reads model from checkpoints/tiny-gpt folder, asks for a prompt and generates text)

uv run python inference.py --checkpoint tiny-gpt-experiment2 
(Reads model from checkpoints/tiny-gpt-experiment2 folder, asks for a prompt and generates text)

Sample Inference prompts:
The history of
Science and technology
The United States

### LLM fine-tuning

#### Step 1: Load a pre-trained model
We'll use a small pretrained model DistilGPT-2 and gradually adapt it towards software engineering and business intelligence topics. This first exercise is not yet full instruction fine-tuning (because DistilGPT-2 is a text-generation model, not an instruction-following assistant). We're teaching the model to continue domain-specific text.
- baseline.py - Loads a pretrained model DistilGPT2 and tries a few prompts to check its current performance:

cd fine_tuning
uv run python baseline.py

#### Step 2: Prepare our fine-tuning dataset
data/train.txt - Training dataset. The model learns from these paragraphs by predicting their next tokens.
data/validation.txt -  Validation dataset. Not used during training. We use these paragraphs to check whether the model has learned patterns that generalize beyond its training examples.

#### Step 3: Fine-tune the model (time taken: 39 seconds)
uv run python finetune.py

#### Step 4: Test the fine-tuned model

uv run python inference.py

### Step 5 : Instruction fine-tuning
In Instruction fine-tuning, the model learns to respond to a user instruction rather than simply continue an arbitrary paragraph.
The insstruction dataset is typically in the format:

--### Instruction:
Question

--### Response:
Answer

Here model learn the response specific to an instruction, not merely reproduce/ complete the text in instruction. This can be achieved by a technique called "Prompt masking". Here the model sees the complete sequence (prompt, instruction and response) but loss is calculated only on the response.

uv run python instruction_finetune.py

### Step 6 : Test Instruction following

uv run python instruction_inference.py

















































