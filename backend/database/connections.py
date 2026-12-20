from sqlalchemy import create_engine

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker
from pathlib import Path

BAS_DIR = Path(__file__).resolve().parents[2]
DB_PATH = BAS_DIR/ "data"/ "conversations.db"
DB_URL = f"sqlite:///{DB_PATH}"# tells which database ?


#create a engine to run queries
engine = create_engine(
    DB_URL , 
    connect_args = {"check_same_thread":False}# Allows connections to be used across threads, useful for web applications.
)

#create session factory 
SessionLocal = sessionmaker( # a session is used to perform a db operations
    bind=engine,# connects our session with the db engine
    autoflush=False,# does not fushes changes pending automatically
    autocommit=False # Requires explicict trasc commits
)


#use this class when defining our database tables as Python classes
class Base(DeclarativeBase):
    pass


    
    