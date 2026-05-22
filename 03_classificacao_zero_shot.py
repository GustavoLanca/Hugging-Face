from transformers import pipeline

classificador = pipeline("zero-shot-classification",
                         model="facebook/bart-large-mnli")

texto = """
O novo smartphone possui câmera de 108MP, processador de última geração
e bateria que dura o dia inteiro. Uma revolução tecnológica!
"""

categorias = ["tecnologia", "esportes", "política", "saúde", "culinária"]

print("=" * 60)
print("CLASSIFICAÇÃO ZERO-SHOT")
print("=" * 60)

print(f"Texto: {texto.strip()}")
print(f"Categorias: {categorias}")
print()

resultado = classificador(texto, categorias)

print("Ranking:")
print("-" * 40)
for rotulo, score in zip(resultado["labels"], resultado["scores"]):
    print(f"  {rotulo:15s} -> {score:.2%}")
print()

comentarios = [
    "Esse produto é horrível, nunca compre!",
    "Ótimo atendimento, recomendo muito!",
    "Preço justo e entrega rápida.",
]

categorias_review = ["positivo", "negativo", "neutro"]

print("Classificando comentários:")
print("-" * 40)
for comentario in comentarios:
    res = classificador(comentario, categorias_review)
    melhor = res["labels"][0]
    confianca = res["scores"][0]
    print(f"  '{comentario[:40]}...'")
    print(f"    -> {melhor} ({confianca:.2%})")
