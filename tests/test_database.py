from backend.database.connections import engine , Base
from backend.database.models import Chat , Message


print("Registration tables :")
Base.metadata.create_all(bind=engine)

print(Base.metadata.tables.keys())
assert "chats" in Base.metadata.tables
assert "messages" in Base.metadata.tables

print("Both models registered successfully!")

with engine.connect() as connection :
    print("Database connected successfully");