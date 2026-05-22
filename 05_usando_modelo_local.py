from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification

NOME_MODELO = "distilbert-base-uncased-finetuned-sst-2-english"
PASTA_LOCAL = "./modelo_salvo"

print("=" * 60)
print("SALVANDO E CARREGANDO MODELO LOCALMENTE")
print("=" * 60)

print(f"\n[1] Baixando modelo '{NOME_MODELO}' do Hub...")
tokenizer = AutoTokenizer.from_pretrained(NOME_MODELO)
modelo = AutoModelForSequenceClassification.from_pretrained(NOME_MODELO)

print(f"[2] Salvando em: {PASTA_LOCAL}")
tokenizer.save_pretrained(PASTA_LOCAL)
modelo.save_pretrained(PASTA_LOCAL)

print(f"[3] Carregando modelo do disco local...")
tokenizer_local = AutoTokenizer.from_pretrained(PASTA_LOCAL)
modelo_local = AutoModelForSequenceClassification.from_pretrained(PASTA_LOCAL)

classificador = pipeline(
    "sentiment-analysis",
    model=modelo_local,
    tokenizer=tokenizer_local,
)

texto = "This is fantastic!"
resultado = classificador(texto)

print(f"\n[4] Teste: '{texto}' -> {resultado[0]['label']} ({resultado[0]['score']:.4f})")

print("\n" + "=" * 60)
print("ESTRUTURA DA PASTA SALVA:")
print("-" * 60)
import os
for arquivo in os.listdir(PASTA_LOCAL):
    tamanho = os.path.getsize(os.path.join(PASTA_LOCAL, arquivo))
    print(f"  {arquivo:30s} {tamanho:>8,} bytes")
print("=" * 60)
