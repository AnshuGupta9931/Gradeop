# pyrefly: ignore [missing-import]
from sqlalchemy import Column, Integer, String, Float, Boolean, ForeignKey
# pyrefly: ignore [missing-import]
from sqlalchemy.dialects.postgresql import JSONB
# pyrefly: ignore [missing-import]
from pgvector.sqlalchemy import Vector
from database import Base

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True)
    username = Column(String, unique=True, index=True)
    hashed_password = Column(String)
    role = Column(String)

class Exam(Base):
    __tablename__ = "exams"

    id = Column(Integer, primary_key=True)
    student_name = Column(String)
    registration_number = Column(String)
    pdf_s3_url = Column(String)
    status = Column(String, default='pending')
    extracted_text = Column(String)
    embedding = Column(Vector(3072))

class Rubric(Base):
    __tablename__ = "rubrics"

    id = Column(Integer, primary_key=True)
    title = Column(String)
    criteria = Column(JSONB)
    max_score = Column(Float)

class Grade(Base):
    __tablename__ = "grades"

    id = Column(Integer, primary_key=True)
    exam_id = Column(Integer, ForeignKey("exams.id"))
    rubric_id = Column(Integer, ForeignKey("rubrics.id"))
    ai_score = Column(Float)
    max_score = Column(Float)
    justification = Column(JSONB)
    is_approved_by_ta = Column(Boolean, default=False)
    approved_by = Column(String, nullable=True)
    issue_reported = Column(Boolean, default=False)
    issue_text = Column(String, nullable=True)
