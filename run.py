"""Starts the app:  python run.py   (Ctrl+C stops it)"""
import os
import socket
import sys

import uvicorn

from app import config

if __name__ == "__main__":
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", config.API_PORT)) == 0:
            sys.exit(f"Port {config.API_PORT} is already in use. Close that program, or set API_PORT to another number.")
    print(f"\nOpen http://localhost:{config.API_PORT}   (API docs: /docs)\n"
          "The first start downloads a small embedding model and reads the PDFs.\n", flush=True)
    uvicorn.run("app.api:app", host=os.getenv("HOST", "127.0.0.1"), port=config.API_PORT)
