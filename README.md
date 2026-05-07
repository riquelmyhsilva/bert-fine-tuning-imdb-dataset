# BERT Fine-tuning para Análise de Sentimento no dataset do IMDB 

Implementação de classificação binária de sentimento (positivo/negativo) 
usando BERT (bert-base-uncased) fine-tuned no dataset IMDB (20k treino / 5k validação).

Destaques:
- Laço de treinamento próprio (sem Trainer da HuggingFace)
- Acúmulo de gradiente configurável (gradient accumulation)
- Tokenização lazy para eficiência de memória
- Suporte a bfloat16 para redução de uso de VRAM
- Verificação de overfit em mini-batch antes do treino completo

Stack: PyTorch · HuggingFace Transformers · BERT
