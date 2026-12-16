# Sentiment Analysis using Bidirectional LSTM on IMDB Dataset

**Overview**

This project implements a sentiment analysis model using a Bidirectional Long Short-Term Memory (Bi-LSTM) network to classify movie reviews as positive or negative. The model is trained on the IMDB dataset, a widely-used benchmark for sentiment analysis tasks. The main goal is to predict whether a given review is positive or negative based on the text.

**Dataset**

The IMDB dataset consists of 50,000 movie reviews, equally split between positive and negative reviews. Each review is encoded as a sequence of integers, where each integer represents a word in the vocabulary. In this project, the vocabulary size is limited to the top 10,000 most frequent words to reduce model complexity and training time.

**Key Features:**

- Training Set: 25,000 reviews (50% positive, 50% negative)
- Test Set: 25,000 reviews (50% positive, 50% negative)
- Review Length: Reviews are padded to a fixed length of 200 words to ensure uniformity in input size.

**Model Architecture**

The model consists of the following layers:

- Embedding Layer: This converts the input words into dense vectors of fixed size (128). Each word in the review is mapped to a vector from the embedding matrix.
- Bidirectional LSTM: The LSTM layer processes the input text, capturing long-term dependencies from both forward and backward directions. This improves the model's understanding of context in the reviews.
- Global Max Pooling: This layer pools the most important features from the output of the LSTM layer, enhancing Recurrent Neural Networks using Bidirectional LSTM (BI-LSTM) Networks
- Dropout Layer: This regularization technique prevents overfitting by randomly setting a fraction of input units to 0 during training.
- Dense Layer with Sigmoid Activation: The final layer produces a binary output (0 or 1), where 0 represents a negative sentiment and 1 represents a positive sentiment.

**Training Process**

The model is compiled using:

- Loss Function: Binary Cross-Entropy, appropriate for binary classification tasks.
- Optimizer: Adam, an efficient gradient-based optimization algorithm.
- Metrics: Accuracy, to track the performance of the model during training.
- The model is trained with a batch size of 32 for up to 12 epochs. A deterministic 20% split of the training data is used for validation; the separate IMDB test set is evaluated only after training.

The held-out test report includes precision, recall, specificity, balanced accuracy, F1, confusion counts, and expected calibration error (ECE), in addition to loss and accuracy. ECE summarizes the weighted gap between predicted confidence and observed accuracy across ten equal-width probability bins. These metrics add class-level and probability-quality detail. They do not replace evaluation on new data or prove that the model will generalize beyond IMDB.

Run the dependency-light metric and split tests without downloading IMDB or installing TensorFlow:

```bash
python -m unittest discover -s tests -v
```

**Improvements and Optimizations**

Several optimizations are made to improve both the performance and efficiency of the model:


**Results**

After training, the model’s performance is evaluated on the test set. The training history is plotted to visualize loss and accuracy over epochs, and the held-out test loss and accuracy are printed after training.

**Requirements**

1. TensorFlow 2.x
2. NumPy
3. Matplotlib

To install the required packages, you can use:
pip install tensorflow numpy matplotlib

**How to Run**

- Clone this repository.
- Ensure the IMDB dataset is available (TensorFlow automatically downloads it).
- Train and evaluate the model:

  ```bash
  python Bidirectional-LSTM-Networks
  ```

To print the companion recreation prompt without making an API request:

```bash
python Recreate-BLTSM-Model-Using-Prompt > bilstm-recreation-prompt.txt
```

**Accuracy Improvement using Bidirectional LSTM**

![image](https://github.com/user-attachments/assets/821a5599-9172-4dda-9f66-b0dad623a2bf)

**Why Bidirectional LTSM?**

1. Capturing Context from Both Directions

Unlike standard LSTM, which processes text in only one direction (left to right or right to left), BiLSTM processes input sequences forward and backward.
This helps understand word dependencies more effectively, which is crucial in sentiment analysis where context can change meaning (e.g., "not very good" vs. "very good").

2. Improved Sentiment Classification for Complex Sentences

Sentences with negations, sarcasm, or long-range dependencies are better handled by BiLSTM.
Example: "I thought the movie would be bad, but it was actually amazing."
Standard LSTM may misinterpret "bad" early on.
BiLSTM understands the full sentence context before making a decision.

3. More Accurate Word Representations

Words can have different meanings based on context (e.g., *"bank" as a financial institution vs. riverbank).
BiLSTM considers both previous and future words, leading to richer word embeddings and better sentiment detection.

4. Can Be Extended with Pre-trained Word Embeddings

BiLSTM models can use pretrained word vectors such as Word2Vec or GloVe. This script does not load pretrained vectors; its trainable embedding layer learns from the IMDB training split.

5. Better Handling of Long Sentences

Compared to traditional RNNs, which suffer from the vanishing gradient problem, LSTMs (and BiLSTMs) retain long-term dependencies better.
This is useful for sentiment analysis on long-form reviews, social media posts, or articles.
