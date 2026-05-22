from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

NOME_MODELO = "distilbert-base-uncased-finetuned-sst-2-english"

print("=" * 60)
print("CARREGANDO TOKENIZER E MODELO SEPARADAMENTE")
print("=" * 60)

print(f"\n[1] Carregando tokenizer: {NOME_MODELO}")
tokenizer = AutoTokenizer.from_pretrained(NOME_MODELO)

print(f"[2] Carregando modelo: {NOME_MODELO}")
modelo = AutoModelForSequenceClassification.from_pretrained(NOME_MODELO)

texto = "Hugging Face is amazing!"

print(f"\n[3] Tokenizando: '{texto}'")
tokens = tokenizer(texto, return_tensors="pt")

print(f"\ninput_ids:       {tokens['input_ids'].tolist()}")
print(f"attention_mask:  {tokens['attention_mask'].tolist()}")

decodificado = tokenizer.decode(tokens['input_ids'][0])
print(f"\nDecodificado: '{decodificado}'")
print(f"(Nota: [CLS] e [SEP] são tokens especiais adicionados pelo modelo)")

print(f"\n[4] Fazendo predição...")
with torch.no_grad():
    saida = modelo(**tokens)

logits = saida.logits
probabilidades = torch.nn.functional.softmax(logits, dim=-1)

print(f"\nLogits (valores brutos): {logits.tolist()}")
print(f"Probabilidades: {probabilidades.tolist()}")

rotulos = ["NEGATIVE", "POSITIVE"]
classe_predita = torch.argmax(logits, dim=-1).item()

print(f"\nResultado: {rotulos[classe_predita]} "
      f"({probabilidades[0][classe_predita]:.4f} de confiança)")

print("\n" + "=" * 60)
print("RESUMO DO FLUXO:")
print("  1. Texto bruto -> Tokenizer -> input_ids + attention_mask")
print("  2. input_ids + attention_mask -> Modelo -> logits")
print("  3. logits -> softmax -> probabilidades -> rótulo final")
print("=" * 60)
