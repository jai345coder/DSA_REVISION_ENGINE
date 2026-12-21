from backend.conversation.conversation_manager import (
    start_conversation,
    send_messages
)

chat_id = start_conversation("DSA Revision")
print("💾 chat ID :" , chat_id)
response = send_messages(
    "a297d305-936c-4e03-b625-0aa033d4d982",
    "what is two pointer explain in 10 words"
)
# a297d305-936c-4e03-b625-0aa033d4d982
# print("✅ AI Response:", response)

# response = send_messages(
#     chat_id,
#     "Give me a simple example"
# )

# print("✅ AI Follow-up:", response)