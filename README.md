# Implementation of Transformer Architecture from Scratch

This project implements the Transformer architecture (Vaswani et al., 2017) from scratch using PyTorch. It is designed for machine translation tasks.

## Project Structure

The project consists of four main Jupyter notebooks, each handling a specific part of the pipeline:

1.  **`tokenizer.ipynb`**:
    *   Trains a Byte-Pair Encoding (BPE) tokenizer.
    *   Saves the trained tokenizer to `tokenizer.json`.

2.  **`preprocess.ipynb`**:
    *   Reads the raw dataset (`wmt14_translate_de-en_train.csv`).
    *   Uses the trained tokenizer to encode German and English sentences.
    *   Filters out sentences that exceed a specified length threshold.
    *   Saves the processed and cleaned data to `train_data_cleaned.pkl` for training.

3.  **`train.ipynb`**:
    *   Contains the full implementation of the Transformer model components:
        *   Positional Encoding
        *   Multi-Head Attention (Scaled Dot-Product Attention)
        *   Feed-Forward Networks
        *   Encoder and Decoder Layers
    *   Defines the training loop, loss function, and optimizer.
    *   Loads the preprocessed data and trains the model.
    *   Saves model checkpoints during training.

4.  **`evaluate.ipynb`**:
    *   Loads a saved model checkpoint (e.g., `checkpoint_step_100000.pth`).
    *   Extracts training history.
    *   Visualizes the training progress using Matplotlib.

## Requirements
To run this project, you need the following libraries:

*   PyTorch
*   Pandas
*   Tokenizers (Hugging Face)
*   Tqdm
*   Matplotlib
*   NumPy

You can install the dependencies using pip:

```bash
pip install torch pandas tokenizers tqdm matplotlib numpy
```

## Usage

Follow these steps to run the project:

1.  **Prepare Data**: Ensure you have the `wmt14_translate_de-en_train.csv` dataset in the project directory.

2.  **Train Tokenizer**:
    Run `tokenizer.ipynb` to generate the `tokenizer.json` file.

3.  **Preprocess Data**:
    Run `preprocess.ipynb`. This will read the CSV, use the tokenizer, and create `train_data_cleaned.pkl`.

4.  **Train Model**:
    Run `train.ipynb` to start training. The model will save checkpoints periodically.

5.  **Evaluate**:
    Run `evaluate.ipynb` to visualize the training loss and gradients. *Note: You may need to update the `CHECKPOINT_PATH` variable in this notebook to point to your specific checkpoint file.*

## References

*   Vaswani, A., et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
