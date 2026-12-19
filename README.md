:::writing{variant="document" id="73192"}
# Multilingual Conversation Chatbot

A multilingual conversational chatbot designed to generate context-aware responses in:

- English
- Egyptian Arabic
- Modern Standard Arabic (MSA)

## Project Overview

This project explores neural conversational models for multilingual dialogue generation. It uses three different approaches:

1. **BiLSTM with Bahdanau Attention** – A sequence-to-sequence model implemented using PyTorch.
2. **Transformer from Scratch** – A custom encoder-decoder Transformer implemented in PyTorch.
3. **mT5** – A pretrained multilingual text-to-text Transformer fine-tuned for conversational response generation.

## Dataset

The project combines three dialogue datasets:

- DailyDialog – English conversations.
- AEConvs – Modern Standard Arabic conversations.
- ShawarmaChats – Egyptian Arabic and Modern Standard Arabic conversations.

The final processed dataset contains 188,935 dialogue examples across training, validation, and test splits.

Data preprocessing includes duplicate removal, split-overlap checks, and multilingual tokenization.

## Repository Structure

```text
Multilingual-Conversation-Chatbot/
├── chatbot_demo.py
├── requirements.txt
└── README.md
```

## Technologies

- Python
- PyTorch
- Hugging Face Transformers
- SentencePiece
- Gradio
- Google Colab

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Running the Chatbot

1. Open the chatbot notebook or Python script in Google Colab.
2. Mount Google Drive.
3. Make sure the project datasets, tokenizer, and trained model checkpoints are available in the expected Google Drive directory.
4. Install the dependencies.
5. Run the application cells to launch the Gradio chatbot interface.

**Note:** Model checkpoints, tokenized datasets, and other large files are stored separately on Google Drive and are not included in this repository.

## Evaluation

The models are evaluated using:

- Test Loss
- Perplexity
- BLEU
- ROUGE-L

The evaluation compares model performance across English, Egyptian Arabic, and Modern Standard Arabic.

## Project Goal

The goal is to study and compare different neural architectures for multilingual conversational response generation and analyze their strengths and limitations.

## Authors

Multilingual Conversation Chatbot Project – NLP Final Project.
:::
