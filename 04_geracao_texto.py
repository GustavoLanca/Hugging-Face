from transformers import pipeline

print("=" * 60)
print("GERAÇÃO DE TEXTO (GPT-2)")
print("=" * 60)

gerador = pipeline("text-generation", model="gpt2")

prompt = "Artificial intelligence will"

print(f"Prompt: '{prompt}'")
print()

resultados = gerador(
    prompt,
    max_length=50,
    temperature=0.7,
    do_sample=True,
    num_return_sequences=3,
)

for i, resultado in enumerate(resultados, 1):
    print(f"  Geração {i}:")
    print(f"    {resultado['generated_text']}")
    print()

print("Comparando temperatures:")
print("-" * 40)

for temp in [0.2, 0.7, 1.5]:
    res = gerador(
        "The future of AI is",
        max_length=30,
        temperature=temp,
        do_sample=True,
    )[0]["generated_text"]

    print(f"  temp={temp}: {res}")
    print()
