from transformers import pipeline

# Load public summarization model
summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")

def llm_summarise(prompt):
    try:
        result = summarizer(prompt, max_length=60, min_length=20, do_sample=False)
        return result[0]["summary_text"]
    except Exception as e:
        print(f"LLM summary failed: {e}")
        return prompt[:200] + ("…" if len(prompt) > 200 else "")

# Example usage
sample_text = """
Hi, my name is Alice and I work in robotics.
I’m currently building a drone that can map indoor spaces.
Last week I had a breakthrough with the flight stability algorithms.
My biggest challenge has been sensor fusion with noisy IMU data.
I’m also interested in applying reinforcement learning to drone navigation.
"""

summary = llm_summarise(sample_text)
print("📝 Summary:", summary)
