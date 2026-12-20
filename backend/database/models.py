import uuid # generates unique id for the cchats
from datetime import datetime , timezone
from sqlalchemy import String, DateTime , ForeignKey , Text
from sqlalchemy.orm import Mapped, mapped_column , relationship

from backend.database.connections import Base

# add chat class
class Chat(Base):
    __tablename__ = "chats"
    
    chat_id : Mapped[str] = mapped_column(
        String(36),
        primary_key= True,
        default = lambda:str(uuid.uuid4())
    )
    
    title : Mapped[str] = mapped_column(String(255) , nullable = False)
    created_At : Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default = lambda: datetime.now(timezone.utc)
    )
    
    updated_At: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda:datetime.now(timezone.utc),
        onupdate= lambda: datetime.now(timezone.utc)
        
    )
    messages: Mapped[list["Message"]] = relationship(
    back_populates="chat",
    cascade="all, delete-orphan"
)
    
    user_id:Mapped[str | None] = mapped_column(
        String(36),
        nullable=True
    )
    
class Message(Base):
    __tablename__ = "messages"
    
    msg_id:Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid.uuid4())
    )
    
    chat_id:Mapped[str] = mapped_column(
        String (36),
        ForeignKey("chats.chat_id" , ondelete="CASCADE"), # deleting a chat will also delete its messages
        nullable=False
    )
    
    created_At: Mapped[str] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc)
    )

    role: Mapped[str] = mapped_column(
        String(20),
        nullable=False
    )

    content: Mapped[str] = mapped_column(
        Text,
        nullable=False
    )

    chat: Mapped["Chat"] = relationship(
        back_populates="messages"
    )

    