from backend.conversation.conversation_manager import get_connection
from backend.conversation.conversations_repository import (create_chat , save_messages , get_messages)
connection = get_connection()
print("Database connected!")
connection.close()



chat = create_chat("DSA revision")
print("Chat created!")
print("Chat ID:", chat.chat_id)
print("Chat title:", chat.title)



user_msg = save_messages(
    chat.chat_id,
    "user",
    "Explain dynamic programming"
)

# Save assistant message
ai_msg = save_messages(
    chat.chat_id,
    "assistant",
    "Dynamic programming solves problems by reusing results of smaller subproblems."
)

print("Chat ID:", chat.chat_id)
print("User message:", user_msg.content)
print("AI message:", ai_msg.content)



history = get_messages(chat.chat_id)

print("\nConversation History:")

for msg in history:
    print(msg.role, ":", msg.content)