from openai import OpenAI

# Set up Groq client
client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key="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" #API key
)

question_text = "What is the capital of Canada?" #test question

response = client.chat.completions.create(
    model="llama3-70b-8192", 
    messages=[{"role": "user", "content": question_text}],
    temperature=0.7
)

print("AI says:", response.choices[0].message.content)
