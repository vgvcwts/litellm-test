from litellm import completion

response = completion(
    model="ollama_chat/llama2",
    messages=[{"role": "user", "content": "What is the capital of Japan?"}],
    api_base="http://localhost:11434"
)
print(response["choices"][0]["message"]["content"])

