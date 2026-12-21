import sqlite3 
from pathlib import Path
from backend.conversation.conversations_repository import (
    create_chat,
    get_messages,
    save_messages
)

from backend.llm.llm_client import response_generator

BASE_DIR = Path(__file__).resolve().parents[2]
DB_PATH = BASE_DIR / "data" / "conversations.db"

def get_connection():
    return sqlite3.connect(DB_PATH)

def start_conversation(title: str):
    chat = create_chat(title)
    return chat.chat_id


def send_messages(chat_id: str , prompt:str):
    # retrive past messages
    messages = get_messages(chat_id)
    
#   store ithem like dictinaries
    history = [
        
        {
            "role":message.role,
            "content":message.content
        }
        
        for message in messages
    ]
    
#    pass them to groq
    print("history of chat :",history)
    response = response_generator(prompt , history)
    # save that user in the data
    save_messages(
                 chat_id=chat_id,
                 role="user",
                 content=prompt
                 
                )
    # save that response in the data
    save_messages(
        chat_id=chat_id,
        role="assistant",
        content=response
    )
    
    return response