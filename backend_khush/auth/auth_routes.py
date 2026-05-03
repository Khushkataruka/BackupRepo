"""
PowerMind — Auth Routes
Signup, Login, and user profile endpoints.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, EmailStr
from sqlalchemy.orm import Session
import bcrypt

from auth import create_access_token
from database import get_db
from database.models import User
from auth.dependencies import get_current_user

logger = logging.getLogger(__name__)

auth_router = APIRouter(prefix="/auth", tags=["Authentication"])

def get_password_hash(password: str) -> str:
    return bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')

def verify_password(plain_password: str, hashed_password: str) -> bool:
    try:
        return bcrypt.checkpw(plain_password.encode('utf-8'), hashed_password.encode('utf-8'))
    except Exception:
        return False


# ── Request / Response schemas ──

class SignupRequest(BaseModel):
    email: str
    username: str
    password: str

class LoginRequest(BaseModel):
    email: str
    password: str

class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: dict

class UserProfile(BaseModel):
    id: str
    email: str
    username: str


# ── Endpoints ──

@auth_router.post("/signup", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
async def signup(req: SignupRequest, db: Session = Depends(get_db)):
    """Register a new user."""
    # Validate
    if len(req.password) < 6:
        raise HTTPException(400, "Password must be at least 6 characters")
    if len(req.username) < 2:
        raise HTTPException(400, "Username must be at least 2 characters")

    # Check duplicates
    if db.query(User).filter(User.email == req.email).first():
        raise HTTPException(409, "Email already registered")
    if db.query(User).filter(User.username == req.username).first():
        raise HTTPException(409, "Username already taken")

    # Create user
    user = User(
        email=req.email,
        username=req.username,
        password_hash=get_password_hash(req.password),
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    # Issue token
    token = create_access_token({"sub": user.id, "email": user.email})
    logger.info("New user registered: %s (%s)", user.username, user.email)

    return AuthResponse(
        access_token=token,
        user={"id": user.id, "email": user.email, "username": user.username},
    )


@auth_router.post("/login", response_model=AuthResponse)
async def login(req: LoginRequest, db: Session = Depends(get_db)):
    """Authenticate and return a JWT token."""
    user = db.query(User).filter(User.email == req.email).first()
    if not user or not verify_password(req.password, user.password_hash):
        raise HTTPException(401, "Invalid email or password")

    token = create_access_token({"sub": user.id, "email": user.email})
    logger.info("User logged in: %s", user.email)

    return AuthResponse(
        access_token=token,
        user={"id": user.id, "email": user.email, "username": user.username},
    )


@auth_router.get("/me", response_model=UserProfile)
async def get_profile(current_user: User = Depends(get_current_user)):
    """Get the current user's profile."""
    return UserProfile(
        id=current_user.id,
        email=current_user.email,
        username=current_user.username,
    )
