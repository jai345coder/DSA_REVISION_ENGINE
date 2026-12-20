from backend.database.connections import SessionLocal
from backend.database.models import Chat
from backend.database.models import Chat, Message

def create_chat(title: str, user_id: str = None):

    db = SessionLocal()

    try:
        chat = Chat(
            title=title,
            user_id=user_id
        )

        db.add(chat)
        db.commit()
        db.refresh(chat)

        return chat

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()



def save_messages(chat_id:str , role : str , content:str):
    db = SessionLocal()
    
    try:
        message = Message(
            chat_id = chat_id,
            role = role,
            content = content
        )
        
        db.add(message)
        db.commit()
        db.refresh(message)
        
        
        return message
    
    except Exception:
        db.rollback()
        raise
    
    finally: 
        db.close()
        
        
        
        
        
def get_messages(chat_id: str):
    db = SessionLocal()

    try:
        messages = (
            db.query(Message)
            .filter(Message.chat_id == chat_id)
            .order_by(Message.created_At.asc())
            .all()
        )

        return messages

    finally:
        db.close()        
        