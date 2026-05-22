from transformers import pipeline


classificador = pipeline("sentiment-analysis")

resultado = classificador("Eu amo programar em Python!")

print("=" * 60)
print("CLASSIFICADOR DE SENTIMENTO (PIPELINE)")
print("=" * 60)

print(f"Frase: 'Eu amo programar em Python!'")
print(f"Rótulo: {resultado[0]['label']}")
print(f"Confiança: {resultado[0]['score']:.4f}")
print()

frases = [
    "Estou muito feliz hoje!",
    "Que dia horrível, tudo deu errado.",
    "O filme foi mediano, nem bom nem ruim.",
]

resultados = classificador(frases)

for frase, res in zip(frases, resultados):
    print(f"  '{frase}'")
    print(f"    -> {res['label']} (confiança: {res['score']:.4f})")
    print()
