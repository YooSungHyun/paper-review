# paper-review

간단하게 논문요약을 리뷰합니다.

LLM사용은 최대한 자제하고 모르는 정보를 탐구하기 위해서만 사용하고, 제가 느낀점을 의역화하여 작성하고있습니다.

LLM학습에 관심이 많습니다.

## 📚 논문 목록

### 🤖 LLM

- [DiffusionGemma까지 달려보기](LLM/DiffusionGemma)
- [Mi:dm 2.0: Korea-centric Bilingual Language Models](LLM/Midm_2.0)
- [Mi:dm K 2.5 Pro](LLM/Midm_2.5_pro)
- **SFT**
  - [Instruction Pre-Training: Language Models are Supervised Multitask Learners](LLM/SFT/Instruction%20Pre-Training)
  - [Injecting New Knowledge Into Large Language Models Via Supervised Fine-Tuning](LLM/SFT/Injecting%20New%20Knowledge%20used%20SFT)
  - [Better & Faster Large Language Models via Multi-token Prediction](LLM/SFT/Multi%20Token%20Prediction)
  - [On the Generalization of SFT: A Reinforcement Learning Perspective with Reward Rectification](LLM/SFT/Dynamic%20Fine-Tuning) *(Dynamic Fine-Tuning)*
  - [ProFit SFT Trainer 구현 검토 및 비교 레포트](LLM/SFT/ProFit)
  - [PEAR SFT Trainer 구현 검토 및 논문-코드 매핑 레포트](LLM/SFT/SFT-for-RL/pear_readme.md) *(SFT-for-RL)*
- **RL**
  - [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](LLM/RL/DAPO)
  - [GDPO: Group reward-Decoupled Normalization Policy Optimization for Multi-reward RL Optimization](LLM/RL/GDPO)
- **Distillation**
  - [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](LLM/Distillation/JSD-Distillation) *(JSD-Distillation)*
  - [MOPD: Multi-Teacher On-Policy Distillation for Capability Integration in LLM Post-Training](LLM/Distillation/Multi-Teacher%20On-Policy%20Distillation)
- **PEFT**
  - [Normalized Low-Rank Adaptation](LLM/PEFT/Normalized%20Low-Rank%20Adaptation)
- **Evaluation**
  - [τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains](LLM/Evaluation/τ-bench)

### 📖 PLM

- [BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension](PLM/BART)
- [RoBERTa: A Robustly Optimized BERT Pretraining Approach](PLM/RoBERTa)
- [Exploring the Limits of Transfer Learning with a Unified Text-To-Text Transformers](PLM/T5) *(T5)*

### 🧱 General

- [Attention Is All You Need](General/Transformers) *(Transformers)*
- [Parameter-Efficient Transfer Learning for NLP](General/Adapter/Adapter.md) *(Adapter)*
- **Merge**
  - [Model Stock: All we need is just a few fine-tuned models](General/Merge/model_stock)
  - [TIES-MERGING: Resolving Interference When Merging Models](General/Merge/ties)

### 🔎 Embedding

- **SentenceEmbedding**
  - [ESimCSE: Enhanced Sample Building Method for Contrastive Learning of Unsupervised Sentence Embedding](Embedding/SentenceEmbedding/ESimSCE)
  - [Efficient Few-Shot Learning Without Prompts](Embedding/SentenceEmbedding/SetFit) *(SetFit)*
- **DocumentEmbedding**
  - [SPECTER: Document-level Representation Learning using Citation-informed Transformers](Embedding/DocumentEmbedding/SPECTER)

### 📈 Time-Series

- [A Decoder-Only Foundation Model For Time-Series Forecasting](Time-Series/TimesFM) *(TimesFM)*
- [TimesFM-3: A zero-shot foundation model for multivariate forecasting](Time-Series/TimesFM-3)
- [TiRex: Zero-Shot Forecasting Across Long and Short Horizons with Enhanced In-Context Learning](Time-Series/TiRex)

### 🎙️ SpeechToText

- [Conformer: Convolution-augmented Transformer for Speech Recognition](SpeechToText/Conformer)
- [Intermediate Loss Regularization For CTC-Based Speech Recognition](SpeechToText/CTC)
- [wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations](SpeechToText/Wav2Vec2.0)
- **StreamingModel**
  - [Sequence Transduction with Recurrent Neural Network](SpeechToText/StreamingModel/RNN_Transducer) *(RNN-Transducer)*
  - [Transformer Transducer: A Streamable Speech Recognition Model with Transformer Encoders and RNN-T Loss](SpeechToText/StreamingModel/Transformer_Transducer/Transformer_Transducer.md)
- **LanguageModel**
  - [ASR Rescoring and Confidence Estimation with ELECTRA](SpeechToText/LanguageModel/ELECTRA_LM)
  - [Korean Tokenization for Beam Search Rescoring in Speech Recognition](SpeechToText/LanguageModel/korean_trailing_tokenizer)

### 🔊 TTS

- [YourTTS: Towards Zero-Shot Multi-Speaker TTS and Zero-Shot Voice Conversion for everyone](TTS/YourTTS/review.md)
- [Zero-Shot Multi-Speaker Text-To-Speech with State-of-the-art Neural Speaker Embeddings](TTS/ZeroshotSidEmbTTS/ZERO-SHOT%20MULTI-SPEAKER%20TEXT-TO-SPEECH%20WITH%20STATE-OF-THE-ART%20NEURAL%20SPEAKER%20EMBEDDINGS.md)

### 🗣️ TextlessSpeech

- [Generative Spoken Language Modeling from Raw Audio](TextlessSpeech/GSLM) *(GSLM)*

### 👁️ Vision

- [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](Vision/ViT) *(ViT)*
- [Swin Transformer: Hierarchical Vision Transformer using Shifted Windows](Vision/Swin-Transformer-v1)
- [TrOCR: Transformer-based Optical Character Recognition with Pre-trained Models](Vision/TrOCR)
- [Zero-Shot Text-to-Image Generation](Vision/DALL-E) *(DALL-E)*
- **GAN**
  - [Freeze the Discriminator: a Simple Baseline for Fine-Tuning GANs](Vision/GAN/FreezeD/FreezeD.md) *(FreezeD)*
