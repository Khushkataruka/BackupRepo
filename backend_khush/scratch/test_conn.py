
import requests
import json

def test_chat():
    url = "http://127.0.0.1:8000/chat"
    # Note: No auth here because we added router to root without Depends(get_current_user) in some cases? 
    # Actually server.py has: app.include_router(router)
    # But routes.py Depends(get_current_user) on chat_stream?
    
    # Let's find a valid user or use a dummy one if auth is disabled for local.
    # Actually, let's just try to hit /models first.
    try:
        res = requests.get("http://127.0.0.1:8000/models")
        print("Models:", res.json())
    except Exception as e:
        print("Failed to hit /models:", e)

if __name__ == "__main__":
    test_chat()
