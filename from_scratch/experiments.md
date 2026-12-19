## Experiments
### 1. Experiment 1 (Baseline) (took less than a minute)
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

### 2. Experiment 2 (took ~2 minutes)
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

### 3. Experiment 3 (~26 minutes)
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

### 4. Experiment 4 (~ 70 minutes)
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

### 5. Experiment 5 (~ 37 minutes)
Training Text = Entire WikiText-2 training split (2.4 million tokens)
BLOCK_SIZE = 128
BATCH_SIZE = 4
TRAINING_STEPS = 7500
EMBEDDING_DIM = 128
TRANSFORMER_LAYERS = 4
ATTENTION_HEADS = 4
LEARNING_RATE = 0.0001

7.24M parameters
Initial loss 9.3678
Final loss 5.9886
The loss decreased by approximately 36.07%
Inference Result: worse answer, our earlier learning rate was better. Conclusion: A smaller learning rate results in smaller learning steps for better learning, but the downside is that it requires more learning iterations. Our current iterations were likely not sufficient and hence learning wasn't complete.

### 6. Experiment 6 - Evaluation (Measuring learning quality)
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

Results from Experiment 5 checkpoint
-------------------------
Training loss:   5.8259
Validation loss: 6.0229