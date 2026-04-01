# BiLSTM Emotion Recognition

> **Disclaimer:** This project was originally part of a larger team project involving different models.

In this project, we implement a simple BiLSTM neural network, which is a type of recurrent neural network (RNN), to recognize emotions in text. It improves upon traditional RNNs by solving the vanishing and exploding gradient problem and allows modeling long-term dependencies.

The main goal was to just get familiar with the architecture, not necesserily to achieve the best performance.

## Dataset

The dataset used originates from the WASSA-2017 Shared Task on Emotion Intensity in Tweets. It consists of tweets labeled with one of four primary emotions: anger, fear, joy, and sadness. Each tweet is annotated with an associated emotion and a real-valued intensity score ranging from 0 to 1, indicating how strongly the emotion is expressed. The dataset is divided into training, validation (development), and testing splits, each stored in separate files for each emotion category.

## Preprocessing

Preprocessing involved converting tweets to lowercase, translating emojis into descriptive text, removing URLs, mentions, hashtags, and special characters, tokenizing sentences, filtering out stopwords, and applying lemmatization to normalize words. After preprocessing, the text data was vectorized using TF-IDF Vectorization to transform tweets into numerical representations suitable for machine learning models.

## Baseline Model

A Multinomial Naive Bayes classifier was implemented as a baseline to assess initial classification performance. The TF-IDF vectors from the training set were utilized to train the MNB model, with labels encoded using Label Encoding. The model’s performance was validated on the validation set, reporting accuracy and classification metrics (precision, recall, and F1-score) to benchmark subsequent advanced model implementations.

## BiLSTM Model

For our word embedding, we will use `glove-wiki-gigaword-100`, which contains pre-trained GloVe vectors based on a large corpus of data. Every word is transformed into a vector of 100 dimensions. Each dataset has been split into smaller batches of size 64. Sentences are also padded to a uniform length within their respective datasets; we used the length of the longest sentence. The data is then put through 3 BiLSTMs (LSTMs that allow information to flow forward and backward), and the final layer is a linear layer with a softmax activation function. The model is trained via backpropagation using the cross-entropy loss, with rescaled weights since the dataset is imbalanced, and the Adam optimizer with a learning rate of 0.005. Early stopping with patience 5 has been implemented to minimize overfitting.