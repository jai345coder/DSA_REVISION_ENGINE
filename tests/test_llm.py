# user interaction zones sends prompts and check responses
from backend.llm.llm_client import get_groq_client , response_generator

client = get_groq_client()


print("+ Groq client initated successfully!")
print(type(client))
history = []
# asking llm questions
# prompt = "what topics did i asked you till now in dsa ?"
# content = response_generator(prompt)
# print(f"Groq response |||: {content}")


r1 = response_generator("What is Prefix Sum?", history)
r2 = response_generator("What is DP?", history)
r3 = response_generator("List all my previous user questions in chronological order.", history)


print("response 3 :" , r3 )
