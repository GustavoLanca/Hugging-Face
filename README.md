# Projeto de Aprendizado: Hugging Face 🚀

Projeto simples e comentado para aprender os fundamentos do ecossistema Hugging Face.

## Pré-requisitos

```bash
pip install -r requirements.txt
```

## Sumário

| Arquivo | O que você vai aprender |
|---------|------------------------|
| `01_pipeline_exemplo.py` | Pipeline - a forma mais fácil de usar modelos |
| `02_tokenizer_e_modelo.py` | Como tokenizer + modelo funcionam "por baixo dos panos" |
| `03_classificacao_zero_shot.py` | Classificar texto sem treinar o modelo (zero-shot) |
| `04_geracao_texto.py` | Gerar texto com GPT-2 e控制ar criatividade (temperature) |
| `05_usando_modelo_local.py` | Salvar e carregar modelos localmente (offline/produção) |
| `06_dataset_exemplo.py` | Trabalhar com datasets do Hugging Face |

## Como usar

Execute cada arquivo em ordem crescente:

```bash
python 01_pipeline_exemplo.py
python 02_tokenizer_e_modelo.py
# ... e assim por diante
```

## Conceitos principais aprendidos

1. **Pipeline**: abstração pronta para usar (não se preocupe com detalhes)
2. **Tokenizer**: converte texto → números que o modelo entende
3. **Modelo**: a rede neural que processa os números e devolve predições
4. **Hub**: repositório público com milhares de modelos e datasets
5. **Zero-shot**: classificar em categorias que o modelo nunca viu
6. **Datasets**: biblioteca com datasets prontos para ML

## Links úteis

- [Hugging Face Hub](https://huggingface.co/models) - explore modelos
- [Documentação Transformers](https://huggingface.co/docs/transformers)
- [Documentação Datasets](https://huggingface.co/docs/datasets)
