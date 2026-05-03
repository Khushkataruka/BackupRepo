from database import SessionLocal, init_db
from database.models import User
from auth.auth_routes import pwd_context

init_db()

db = SessionLocal()
try:
    user = User(
        email="04khushkat@gmail.com",
        username="khush",
        password_hash=pwd_context.hash("khush123"),
    )
    db.add(user)
    db.commit()
    print("Success!")
except Exception as e:
    import traceback
    traceback.print_exc()
finally:
    db.close()
