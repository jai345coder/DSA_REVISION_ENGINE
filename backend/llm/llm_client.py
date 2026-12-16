# creates and configs the groq client
import os
from dotenv import load_dotenv
from groq import Groq
# system prompt to control AI behaviour
from backend.llm.prompts.system_prompt import SYSTEM_PROMPT

load_dotenv()
# fetching api key using os
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

def get_groq_client():#setting up authenticated client 
    api_key = GROQ_API_KEY

    if not api_key :
        raise ValueError("API KEY IS REQUIRED")

    client = Groq(api_key=api_key)
    print("+ Groq client ready ")
    return client









# function to generate response using llms
def response_generator(prompt , conversation_history = None):
    client = get_groq_client()# X
   
    # initialize the history if no perivous history
    if conversation_history is None :
        conversation_history = []


   

    compeletion = client.chat.completions.create(
        model="openai/gpt-oss-20b",
       messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        *conversation_history,
        {
            "role": "user",
            "content": prompt
        }
    ]
    )
# choices -> [0] -> message -> content
    response = compeletion.choices[0].message.content
 # Save messages only after successful response
    conversation_history.append({
        "role": "user",
        "content": prompt
    })
    # save AI response in the history
    conversation_history.append({
        "role":"assistant",
        "content":response
    })
    print("history :" , conversation_history)
    print(f"history size : {len(conversation_history)}")
    return response
