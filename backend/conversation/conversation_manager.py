import sqlite3 
from pathlib import Path
from backend.conversation.conversations_repository import create_chat

BASE_DIR = Path(__file__).resolve().parents[2]
DB_PATH = BASE_DIR / "data" / "conversations.db"

def get_connection():
    return sqlite3.connect(DB_PATH)

def start_conversation(title: str):
    chat = create_chat(title)
    return chat.chat_id
    
