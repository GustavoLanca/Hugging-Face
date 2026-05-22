from transformers import pipeline
from datasets import load_dataset

print("=" * 60)
print("TRABALHANDO COM DATASETS DO HUGGING FACE")
print("=" * 60)

print("\n[1] Carregando dataset 'imdb'...")
dataset = load_dataset("imdb", split="test")

print(f"\n[2] Estrutura do dataset:")
print(f"    Quantidade de exemplos: {len(dataset)}")
print(f"    Colunas: {dataset.column_names}")
print(f"    Primeiro exemplo:")
print(f"      Texto: {dataset[0]['text'][:100]}...")
print(f"      Rótulo: {dataset[0]['label']} (0=negativo, 1=positivo)")
print()

print("[3] Classificando 5 exemplos com modelo de sentimento:")
print("-" * 60)

classificador = pipeline("sentiment-analysis")

acertos = 0
total = 5

for i in range(total):
    texto = dataset[i]["text"][:200]
    rotulo_real = dataset[i]["label"]

    resultado = classificador(texto)[0]
    rotulo_pred = resultado["label"]
    score = resultado["score"]

    pred_num = 1 if rotulo_pred == "POSITIVE" else 0
    acertou = pred_num == rotulo_real

    print(f"  Exemplo {i+1}:")
    print(f"    Texto: {texto[:80]}...")
    print(f"    Real: {'POSITIVE' if rotulo_real else 'NEGATIVE'}")
    print(f"    Pred: {rotulo_pred} (conf: {score:.2%})")
    print(f"    {'✓ ACERTOU' if acertou else '✗ ERROU'}")
    print()

    if acertou:
        acertos += 1

print(f"\nAcurácia: {acertos}/{total} ({acertos/total:.0%})")
