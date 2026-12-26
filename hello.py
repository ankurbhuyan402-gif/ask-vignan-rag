import ollama

MODEL = "hf.co/bartowski/Llama-3.2-3B-Instruct-uncensored-GGUF:Q4_K_M"

ollama.pull(MODEL)  # downloads only what's missing

messages = [{"role": "system", "content": "You are a helpful assistant."}]

print("Type 'exit' to quit.")
while True:
    user = input("\nYou: ").strip()
    if user.lower() == "exit":
        break
    if not user:
        continue

    messages.append({"role": "user", "content": user})
    print("Bot: ", end="", flush=True)

    reply = ""
    for chunk in ollama.chat(model=MODEL, messages=messages, stream=True):
        text = chunk["message"]["content"]
        print(text, end="", flush=True)
        reply += text
    print()

    messages.append({"role": "assistant", "content": reply})
    