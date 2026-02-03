# Project 4: Sentiment Analysis on IMDb Reviews - RNNs vs. Transformers

## 1. Project Goal
The objective of this project is to perform sentiment analysis on movie reviews, classifying them as either positive or negative. We will implement and compare two powerful deep learning architectures for sequential data: a classic Long Short-Term Memory (LSTM) network and a modern Transformer-based model.

This project demonstrates proficiency in:
- Text preprocessing for deep learning, including tokenization and padding.
- Understanding and using `Embedding` layers to represent words as dense vectors.
- Building and training a recurrent neural network (LSTM) for sequence classification.
- Implementing a Transformer Encoder block from scratch using Keras layers, including `MultiHeadAttention` and `LayerNormalization`.
- Understanding the architectural differences between sequential (RNN) and parallel (Transformer) processing of text.
- Evaluating and comparing the performance of these two distinct approaches.

## 2. Dataset
- **Source:** [IMDb Movie Reviews Dataset](https://www.tensorflow.org/api_docs/python/tf/keras/datasets/imdb)
- **Description:** A dataset of 50,000 movie reviews, pre-labeled for sentiment (positive/negative). It's a classic binary text classification problem. The data is pre-tokenized, with each word represented by an integer index based on frequency.
- **Challenge:** The models must learn to understand context, negation, and long-range dependencies within the text to make accurate sentiment predictions.

## 3. Models Implemented

### Model 1: Long Short-Term Memory (LSTM) Network
This model represents the classic recurrent approach to handling sequential data.
- **Architecture:**
    - An `Embedding` layer to convert integer word indices into dense vectors.
    - An `LSTM` layer that processes the sequence of word embeddings one by one, maintaining an internal state (memory) to capture context.
    - A `Dense` output layer with a `Sigmoid` activation for binary classification.
- **Strength:** LSTMs are designed to handle sequences and mitigate the vanishing gradient problem of simple RNNs.

### Model 2: Transformer Encoder Model
This model represents the modern, attention-based approach that has revolutionized NLP.
- **Architecture:** We build a custom Transformer Encoder block.
    - An `Embedding` layer, just like the LSTM model.
    - **Positional Encoding:** Added to the word embeddings to give the model information about word order, since the Transformer itself doesn't process data sequentially.
    - **Multi-Head Self-Attention Layer (`MultiHeadAttention`):** This is the core of the Transformer. It allows every word in the sequence to "look at" and weigh the importance of all other words in the sequence, capturing rich contextual relationships in parallel.
    - **Feed-Forward Network:** A small, fully connected network applied to each position independently.
    - **Add & Norm:** Residual connections and `LayerNormalization` are used to stabilize training in deep networks.
- **Strength:** Transformers can capture long-range dependencies more effectively than RNNs and are highly parallelizable, making them more efficient to train on large datasets.

## 4. Key Steps in the Notebook
1.  **Data Loading & Preparation:** Load the pre-tokenized IMDb dataset. Pad all sequences to a uniform length so they can be processed in batches.
2.  **LSTM Model:** Build, compile, and train the LSTM-based sentiment analysis model.
3.  **Transformer Model:**
    -   Implement a custom `TransformerBlock` layer.
    -   Implement a `TokenAndPositionEmbedding` layer to handle the combined word and positional embeddings.
    -   Build the full Transformer classifier model.
4.  **Training:** Train the Transformer model.
5.  **Evaluation & Comparison:**
    -   Evaluate both models on the test set.
    -   Compare their `Accuracy`, `Precision`, `Recall`, and `F1-score`.
    -   Analyze their training curves and final performance.

## 5. Results
| Model                | Test Accuracy | Key Observation                                                                                                     |
|----------------------|---------------|---------------------------------------------------------------------------------------------------------------------|
| LSTM Network         | ~86-88%       | Solid performance, demonstrating a good understanding of sequential context.                                      |
| **Transformer Model**| **~87-89%**   | Achieves slightly better or comparable performance, often with faster training convergence on modern hardware (GPUs). |

This project demonstrates a clear understanding of the evolution of sequence modeling in deep learning. While the performance on this specific dataset is similar, the architectural superiority of the Transformer is clear. Its ability to process text in parallel and its powerful self-attention mechanism are the reasons it has become the foundation for nearly all state-of-the-art NLP models like BERT and GPT.