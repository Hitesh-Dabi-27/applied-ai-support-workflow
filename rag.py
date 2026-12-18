import os
from google import genai

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

with open("policy.txt", "r", encoding="utf-8") as f:
    doc = f.read()

question = "duplicate UPI refund aur 5000 req/min API limit ke rules kya hain?"
res = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=f"Answer ONLY from the document below. If missing, say 'Not in doc'.\n\nDOC:\n{doc}\n\nQ: {question}",
)
print(res.text)