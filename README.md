# 🧠 Project AuthorMind: Book-to-LLM Fine-Tuning Engine

This repository contains an advanced pipeline designed to transform a massive, highly structured 500+ page manuscript into a fine-tuned Large Language Model (LLM). Utilizing **Unsloth**, **QLoRA (4-bit quantization)**, and **Supervised Fine-Tuning (SFT)**, this project captures the specific tone, semantic framework, and domain expertise of an author without hallucinating foundational logic.

## 🏗️ Architectural Overview

The pipeline is split into a robust 3-stage architecture:

1. **The Data Synthesizer (`dataset_generator.py`)**: 
   - Instead of blindly feeding raw text, this script parses the strict hierarchy of the book (Parts > Chapters > Sections).
   - It autonomously generates Alpaca-style Q&A (Instruction-Output) pairs directly from the Markdown structure, creating a highly cohesive `.jsonl` dataset.
2. **The QLoRA Engine (`train_authormind.py`)**: 
   - Leverages **Unsloth** to achieve 2x faster training and 70% less VRAM usage.
   - Applies **Parameter-Efficient Fine-Tuning (PEFT)** by injecting LoRA adapters strictly into the Attention and MLP modules of a base model (e.g., Llama-3 8B), preserving the model's foundational intelligence while layering on the author's specific context.
3. **Inference Ready**: 
   - Outputs optimized LoRA weights ready to be merged or served for RAG (Retrieval-Augmented Generation) applications.

## 🚀 Quick Start

### 1. Install Dependencies
This project requires specific Deep Learning and Hugging Face libraries.
pip install -r requirements.txt

### 2. Generate the Fine-Tuning Dataset
Place your structured manuscript in the `data/` folder as `manuscript.md` (or let the script generate a synthetic EcoSTEM/CSR demo for you):
python dataset_generator.py
*Output: `data/authormind_dataset.jsonl`*

### 3. Initialize the Training Engine
Execute the Unsloth-optimized SFTTrainer. (Note: A CUDA-capable GPU is highly recommended for full execution).
python train_authormind.py

## 🔍 Technical Deep Dive

### Semantic Chunking over Token Chunking
Standard RAG/Fine-Tuning tutorials often split text arbitrarily by token count (e.g., every 512 tokens). This destroys the semantic boundary of a thought. **Project AuthorMind** explicitly respects the author's hierarchy. By converting every distinct `### Section` into a standalone instruction pair, the LLM learns to associate specific thematic concepts with complete, uninterrupted logical arguments.

### Why QLoRA + Unsloth?
Training an 8-Billion parameter model typically requires massive server farms. By quantizing the base model to 4-bit precision (`bitsandbytes`) and training only a tiny fraction of the parameters via Low-Rank Adaptation (`PEFT/LoRA`), this pipeline can run on consumer-grade GPUs. Unsloth further optimizes the Triton kernels, bypassing standard Hugging Face bottlenecks.

---
*Developed as a master-class exploration into Neuro-Symbolic AI, Corporate Sustainability (CSR) modeling, and advanced LLM integration.*