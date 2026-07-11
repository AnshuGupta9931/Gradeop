# pyrefly: ignore [missing-import]
from fastapi import FastAPI, UploadFile, File, Depends, HTTPException, Form
# pyrefly: ignore [missing-import]
from fastapi.security import OAuth2PasswordRequestForm
# pyrefly: ignore [missing-import]
from pydantic import BaseModel
# pyrefly: ignore [missing-import]
from fastapi.middleware.cors import CORSMiddleware
# pyrefly: ignore [missing-import]
from sqlalchemy.orm import Session
# pyrefly: ignore [missing-import]
from sqlalchemy import text
from database import engine, Base, SessionLocal
# pyrefly: ignore [missing-import]
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import models
import json
from grader import grader_app
import auth
import os

with engine.connect() as conn:
    conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
    conn.commit()

models.Base.metadata.create_all(bind=engine)

def seed_users():
    db = SessionLocal()
    try:
        admin_username = os.getenv("ADMIN_USERNAME", "admin")
        admin_password = os.getenv("ADMIN_PASSWORD", "admin_secret")
        if not db.query(models.User).filter(models.User.username == admin_username).first():
            admin = models.User(username=admin_username, hashed_password=auth.get_password_hash(admin_password), role='admin')
            db.add(admin)
        db.commit()
    finally:
        db.close()

seed_users()

app = FastAPI()

class GradeOverrideRequest(BaseModel):
    new_score: float
    ta_notes: str

class GradeIssueRequest(BaseModel):
    issue_text: str

class ResolveIssueRequest(BaseModel):
    new_score: float
    ta_notes: str

class UserCreateRequest(BaseModel):
    username: str
    password: str

class RubricCreate(BaseModel):
    title: str
    max_score: float
    criteria: dict

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
# Allow CORS for the frontend service
origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health_check():
    return {"status": "ok", "message": "Backend is running"}

@app.post("/token")
def login(form_data: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    user = db.query(models.User).filter(models.User.username == form_data.username).first()
    if not user or not auth.verify_password(form_data.password, user.hashed_password):
        raise HTTPException(status_code=400, detail="Incorrect username or password")
    
    access_token_expires = auth.timedelta(minutes=auth.ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = auth.create_access_token(
        data={"sub": user.username}, expires_delta=access_token_expires
    )
    return {"access_token": access_token, "token_type": "bearer", "role": user.role, "username": user.username}

allow_admin = auth.RoleChecker(["admin"])
allow_instructor = auth.RoleChecker(["instructor", "admin"])
allow_instructor_or_ta = auth.RoleChecker(["instructor", "ta", "admin"])
allow_student = auth.RoleChecker(["student"])

@app.post("/users/instructor")
def create_instructor(user_data: UserCreateRequest, db: Session = Depends(get_db), current_user: models.User = Depends(allow_admin)):
    if db.query(models.User).filter(models.User.username == user_data.username).first():
        raise HTTPException(status_code=400, detail="Username already registered")
    new_user = models.User(
        username=user_data.username,
        hashed_password=auth.get_password_hash(user_data.password),
        role="instructor"
    )
    db.add(new_user)
    db.commit()
    return {"message": "Instructor created successfully"}

@app.post("/users/ta")
def create_ta(user_data: UserCreateRequest, db: Session = Depends(get_db), current_user: models.User = Depends(allow_instructor)):
    if db.query(models.User).filter(models.User.username == user_data.username).first():
        raise HTTPException(status_code=400, detail="Username already registered")
    new_user = models.User(
        username=user_data.username,
        hashed_password=auth.get_password_hash(user_data.password),
        role="ta"
    )
    db.add(new_user)
    db.commit()
    return {"message": "TA created successfully"}

@app.post("/users/student")
def create_student(user_data: UserCreateRequest, db: Session = Depends(get_db), current_user: models.User = Depends(allow_instructor_or_ta)):
    if db.query(models.User).filter(models.User.username == user_data.username).first():
        raise HTTPException(status_code=400, detail="Username already registered")
    new_user = models.User(
        username=user_data.username,
        hashed_password=auth.get_password_hash(user_data.password),
        role="student"
    )
    db.add(new_user)
    db.commit()
    return {"message": "Student created successfully"}

import vision

@app.post("/upload-exam")
async def upload_exam(student_name: str = Form(...), registration_number: str = Form(...), file: UploadFile = File(...), db: Session = Depends(get_db), current_user: models.User = Depends(allow_instructor)):
    pdf_bytes = await file.read()
    result = vision.process_exam_pdf(pdf_bytes)
    
    # Generate embeddings
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_api_key=os.environ.get("GEMINI_API_KEY"))
    vector = embeddings.embed_query(result)
    
    # Save the exam to the database
    new_exam = models.Exam(
        student_name=student_name,
        registration_number=registration_number,
        extracted_text=result,
        status='uploaded',
        embedding=vector
    )
    db.add(new_exam)
    db.commit()
    db.refresh(new_exam)
    
    return {"extracted_text": result, "exam_id": new_exam.id}

@app.post("/rubrics")
def create_rubric(rubric_in: RubricCreate, db: Session = Depends(get_db), current_user: models.User = Depends(allow_instructor)):
    new_rubric = models.Rubric(
        title=rubric_in.title,
        max_score=rubric_in.max_score,
        criteria=rubric_in.criteria
    )
    db.add(new_rubric)
    db.commit()
    db.refresh(new_rubric)
    return new_rubric

@app.get("/rubrics")
def get_rubrics(db: Session = Depends(get_db), current_user: models.User = Depends(allow_instructor_or_ta)):
    return db.query(models.Rubric).all()

@app.get("/rubrics/{rubric_id}")
def get_rubric(rubric_id: int, db: Session = Depends(get_db), current_user: models.User = Depends(allow_instructor_or_ta)):
    rubric = db.query(models.Rubric).filter(models.Rubric.id == rubric_id).first()
    if not rubric:
        raise HTTPException(status_code=404, detail="Rubric not found")
    return rubric

@app.put("/rubrics/{rubric_id}")
def update_rubric(rubric_id: int, rubric_in: RubricCreate, db: Session = Depends(get_db), current_user: models.User = Depends(allow_instructor)):
    rubric = db.query(models.Rubric).filter(models.Rubric.id == rubric_id).first()
    if not rubric:
        raise HTTPException(status_code=404, detail="Rubric not found")
    
    rubric.title = rubric_in.title
    rubric.max_score = rubric_in.max_score
    rubric.criteria = rubric_in.criteria
    
    db.commit()
    db.refresh(rubric)
    return rubric

@app.delete("/rubrics/{rubric_id}")
def delete_rubric(rubric_id: int, db: Session = Depends(get_db), current_user: models.User = Depends(allow_instructor)):
    rubric = db.query(models.Rubric).filter(models.Rubric.id == rubric_id).first()
    if not rubric:
        raise HTTPException(status_code=404, detail="Rubric not found")
        
    existing_grade = db.query(models.Grade).filter(models.Grade.rubric_id == rubric_id).first()
    if existing_grade:
        raise HTTPException(status_code=400, detail="Cannot delete rubric as it is already tied to existing grades.")
        
    db.delete(rubric)
    db.commit()
    return {"message": "Rubric deleted successfully"}

@app.post("/grade/{exam_id}")
async def grade_exam_endpoint(exam_id: int, rubric_id: int = None, db: Session = Depends(get_db), current_user: models.User = Depends(allow_instructor)):
    exam = db.query(models.Exam).filter(models.Exam.id == exam_id).first()
    if not exam:
        raise HTTPException(status_code=404, detail="Exam not found")
        
    if not exam.extracted_text:
        raise HTTPException(status_code=400, detail="Exam text not extracted yet")
        
    if rubric_id is None:
        raise HTTPException(status_code=400, detail="A rubric_id must be provided to grade the exam. Please create or select a rubric first.")
        
    rubric = db.query(models.Rubric).filter(models.Rubric.id == rubric_id).first()
    if not rubric:
        raise HTTPException(status_code=400, detail="Rubric not found. Please create or select a valid rubric first.")
        
    # Run LangGraph pipeline
    initial_state = {
        "student_answer": exam.extracted_text,
        "rubric": f"Criteria: {json.dumps(rubric.criteria)}\nMax Score: {rubric.max_score}",
        "exam_id": exam.id,
        "is_plagiarized": False,
        "plagiarism_source_id": None
    }
    
    result_state = grader_app.invoke(initial_state)
    final_grade = result_state["final_grade"]
    
    # Save the result
    grade_record = models.Grade(
        exam_id=exam.id,
        rubric_id=rubric.id,
        ai_score=final_grade.get("score"),
        max_score=final_grade.get("max_score"),
        justification=final_grade,
        is_approved_by_ta=False
    )
    db.add(grade_record)
    
    # Update exam status
    exam.status = 'graded'
    
    db.commit()
    db.refresh(grade_record)
    
    return {"message": "Grading complete", "grade": final_grade}

@app.get("/exams")
def get_exams(db: Session = Depends(get_db)):
    exams = db.query(models.Exam).all()
    return exams

@app.get("/grades/pending")
def get_pending_grades(db: Session = Depends(get_db), current_user: models.User = Depends(allow_instructor_or_ta)):
    results = db.query(models.Grade, models.Exam, models.Rubric)\
        .join(models.Exam, models.Grade.exam_id == models.Exam.id)\
        .join(models.Rubric, models.Grade.rubric_id == models.Rubric.id)\
        .filter(models.Grade.is_approved_by_ta == False)\
        .all()
    
    response = []
    for grade, exam, rubric in results:
        grade_dict = {
            "id": grade.id,
            "exam_id": grade.exam_id,
            "rubric_id": grade.rubric_id,
            "ai_score": grade.ai_score,
            "max_score": grade.max_score,
            "justification": grade.justification,
            "is_approved_by_ta": grade.is_approved_by_ta,
            "exam": {
                "id": exam.id,
                "student_name": exam.student_name,
                "pdf_s3_url": exam.pdf_s3_url,
                "status": exam.status,
                "extracted_text": exam.extracted_text
            },
            "rubric": {
                "id": rubric.id,
                "title": rubric.title,
                "criteria": rubric.criteria,
                "max_score": rubric.max_score
            }
        }
        response.append(grade_dict)
    return response

@app.get("/grade/{grade_id}")
def get_grade(grade_id: int, db: Session = Depends(get_db), current_user: models.User = Depends(allow_instructor_or_ta)):
    grade = db.query(models.Grade).filter(models.Grade.id == grade_id).first()
    if not grade:
        raise HTTPException(status_code=404, detail="Grade not found")
        
    exam = db.query(models.Exam).filter(models.Exam.id == grade.exam_id).first()
    rubric = db.query(models.Rubric).filter(models.Rubric.id == grade.rubric_id).first()
    
    return {
        "grade": {
            "id": grade.id,
            "exam_id": grade.exam_id,
            "rubric_id": grade.rubric_id,
            "ai_score": grade.ai_score,
            "max_score": grade.max_score,
            "justification": grade.justification,
            "is_approved_by_ta": grade.is_approved_by_ta,
            "approved_by": grade.approved_by,
        },
        "exam": {
            "id": exam.id if exam else None,
            "student_name": exam.student_name if exam else None,
            "pdf_s3_url": exam.pdf_s3_url if exam else None,
            "status": exam.status if exam else None,
            "extracted_text": exam.extracted_text if exam else None
        },
        "rubric": {
            "id": rubric.id if rubric else None,
            "title": rubric.title if rubric else None,
            "criteria": rubric.criteria if rubric else None,
            "max_score": rubric.max_score if rubric else None
        }
    }

@app.put("/grade/{grade_id}/approve")
def approve_grade(grade_id: int, db: Session = Depends(get_db), current_user: models.User = Depends(allow_instructor_or_ta)):
    grade = db.query(models.Grade).filter(models.Grade.id == grade_id).first()
    if not grade:
        raise HTTPException(status_code=404, detail="Grade not found")
    
    grade.is_approved_by_ta = True
    grade.approved_by = current_user.username
    db.commit()
    db.refresh(grade)
    return {"message": "Grade approved", "grade": grade}

@app.put("/grade/{grade_id}/override")
def override_grade(grade_id: int, override_data: GradeOverrideRequest, db: Session = Depends(get_db), current_user: models.User = Depends(allow_instructor_or_ta)):
    grade = db.query(models.Grade).filter(models.Grade.id == grade_id).first()
    if not grade:
        raise HTTPException(status_code=404, detail="Grade not found")
    
    grade.ai_score = override_data.new_score
    justification_dict = grade.justification if isinstance(grade.justification, dict) else {"original": grade.justification} if grade.justification else {}
    justification_dict["ta_override_notes"] = override_data.ta_notes
    grade.justification = justification_dict
    grade.is_approved_by_ta = True
    grade.approved_by = current_user.username
    
    db.commit()
    db.refresh(grade)
    return {"message": "Grade overridden successfully", "grade": grade}

@app.get("/my-grades")
def get_my_grades(db: Session = Depends(get_db), current_user: models.User = Depends(allow_student)):
    results = db.query(models.Grade, models.Exam, models.Rubric)\
        .join(models.Exam, models.Grade.exam_id == models.Exam.id)\
        .join(models.Rubric, models.Grade.rubric_id == models.Rubric.id)\
        .filter(models.Grade.is_approved_by_ta == True)\
        .filter(models.Exam.registration_number == current_user.username)\
        .all()
    
    response = []
    for grade, exam, rubric in results:
        grade_dict = {
            "id": grade.id,
            "exam_id": grade.exam_id,
            "rubric_id": grade.rubric_id,
            "ai_score": grade.ai_score,
            "max_score": grade.max_score,
            "justification": grade.justification,
            "is_approved_by_ta": grade.is_approved_by_ta,
            "approved_by": grade.approved_by,
            "issue_reported": grade.issue_reported,
            "issue_text": grade.issue_text,
            "exam": {
                "id": exam.id,
                "student_name": exam.student_name,
                "registration_number": exam.registration_number,
                "pdf_s3_url": exam.pdf_s3_url,
                "status": exam.status,
                "extracted_text": exam.extracted_text
            },
            "rubric": {
                "id": rubric.id,
                "title": rubric.title,
                "criteria": rubric.criteria,
                "max_score": rubric.max_score
            }
        }
        response.append(grade_dict)
    return response

@app.post("/grade/{grade_id}/issue")
def report_issue(grade_id: int, issue_data: GradeIssueRequest, db: Session = Depends(get_db), current_user: models.User = Depends(allow_student)):
    grade = db.query(models.Grade).filter(models.Grade.id == grade_id).first()
    if not grade:
        raise HTTPException(status_code=404, detail="Grade not found")
        
    exam = db.query(models.Exam).filter(models.Exam.id == grade.exam_id).first()
    if not exam or exam.registration_number != current_user.username:
        raise HTTPException(status_code=403, detail="Not authorized to report an issue for this grade")
        
    grade.issue_reported = True
    grade.issue_text = issue_data.issue_text
    db.commit()
    db.refresh(grade)
    return {"message": "Issue reported successfully"}

@app.get("/grades/issues")
def get_reported_issues(db: Session = Depends(get_db), current_user: models.User = Depends(allow_instructor_or_ta)):
    results = db.query(models.Grade, models.Exam, models.Rubric)\
        .join(models.Exam, models.Grade.exam_id == models.Exam.id)\
        .join(models.Rubric, models.Grade.rubric_id == models.Rubric.id)\
        .filter(models.Grade.issue_reported == True)\
        .all()
    
    response = []
    for grade, exam, rubric in results:
        grade_dict = {
            "id": grade.id,
            "exam_id": grade.exam_id,
            "rubric_id": grade.rubric_id,
            "ai_score": grade.ai_score,
            "max_score": grade.max_score,
            "justification": grade.justification,
            "is_approved_by_ta": grade.is_approved_by_ta,
            "approved_by": grade.approved_by,
            "issue_reported": grade.issue_reported,
            "issue_text": grade.issue_text,
            "exam": {
                "id": exam.id,
                "student_name": exam.student_name,
                "registration_number": exam.registration_number,
                "pdf_s3_url": exam.pdf_s3_url,
                "status": exam.status,
                "extracted_text": exam.extracted_text
            },
            "rubric": {
                "id": rubric.id,
                "title": rubric.title,
                "criteria": rubric.criteria,
                "max_score": rubric.max_score
            }
        }
        response.append(grade_dict)
    return response

@app.put("/grade/{grade_id}/resolve-issue")
def resolve_issue(grade_id: int, request: ResolveIssueRequest, db: Session = Depends(get_db), current_user: models.User = Depends(allow_instructor_or_ta)):
    grade = db.query(models.Grade).filter(models.Grade.id == grade_id).first()
    if not grade:
        raise HTTPException(status_code=404, detail="Grade not found")
        
    grade.ai_score = request.new_score
    
    justification_dict = grade.justification if isinstance(grade.justification, dict) else {"original": grade.justification} if grade.justification else {}
    justification_dict["ta_override_notes"] = request.ta_notes
    grade.justification = justification_dict

    grade.issue_reported = False
    grade.issue_text = None
    grade.approved_by = current_user.username
    db.commit()
    db.refresh(grade)
    return {"message": "Issue resolved successfully", "grade": grade}

@app.get("/grades/approved")
def get_approved_grades(db: Session = Depends(get_db), current_user: models.User = Depends(allow_instructor_or_ta)):
    results = db.query(models.Grade, models.Exam, models.Rubric)\
        .join(models.Exam, models.Grade.exam_id == models.Exam.id)\
        .join(models.Rubric, models.Grade.rubric_id == models.Rubric.id)\
        .filter(models.Grade.is_approved_by_ta == True)\
        .all()
    
    response = []
    for grade, exam, rubric in results:
        grade_dict = {
            "id": grade.id,
            "exam_id": grade.exam_id,
            "rubric_id": grade.rubric_id,
            "ai_score": grade.ai_score,
            "max_score": grade.max_score,
            "justification": grade.justification,
            "is_approved_by_ta": grade.is_approved_by_ta,
            "approved_by": grade.approved_by,
            "issue_reported": grade.issue_reported,
            "issue_text": grade.issue_text,
            "exam": {
                "id": exam.id,
                "student_name": exam.student_name,
                "registration_number": exam.registration_number,
                "pdf_s3_url": exam.pdf_s3_url,
                "status": exam.status,
                "extracted_text": exam.extracted_text
            },
            "rubric": {
                "id": rubric.id,
                "title": rubric.title,
                "criteria": rubric.criteria,
                "max_score": rubric.max_score
            }
        }
        response.append(grade_dict)
    return response
