from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import re
import time
from datetime import datetime

app = FastAPI(
    title="ModerateAI ML Service",
    description="AI-powered content moderation API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================== MODELS ====================

class TextInput(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000)
    content_id: Optional[str] = None
    
class BatchInput(BaseModel):
    texts: List[str] = Field(..., max_items=100)

class ModerationResult(BaseModel):
    content_id: Optional[str]
    text_preview: str
    is_spam: bool
    spam_score: float
    is_toxic: bool
    toxicity_score: float
    is_inappropriate: bool
    inappropriate_score: float
    flagged_words: List[str]
    recommendation: str
    confidence: float
    processing_time_ms: float

# ==================== DETECTION LOGIC ====================

# Spam keywords
SPAM_KEYWORDS = [
    'free', 'win', 'winner', 'prize', 'cash', 'money', 'click here',
    'limited time', 'act now', 'buy now', 'discount', 'deal', 'offer',
    'congratulations', 'selected', 'urgent', 'call now', '$$$', 
    'earn money', 'work from home', 'make money fast', 'no experience',
    'guarantee', 'risk free', 'double your', 'lose weight', 'viagra'
]

# Toxic/hate speech keywords
TOXIC_KEYWORDS = [
    'hate', 'kill', 'die', 'stupid', 'idiot', 'dumb', 'loser',
    'shut up', 'trash', 'garbage', 'worthless', 'pathetic'
]

# Inappropriate content
INAPPROPRIATE_KEYWORDS = [
    'drug', 'weapon', 'violence', 'blood', 'murder', 'suicide',
    'explicit', 'adult', 'nsfw', '18+'
]

def preprocess_text(text: str) -> str:
    """Clean and normalize text"""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', 'URL', text)
    text = re.sub(r'\S+@\S+', 'EMAIL', text)
    text = re.sub(r'\d+', 'NUM', text)
    text = ' '.join(text.split())
    return text

def detect_spam(text: str) -> tuple[bool, float, List[str]]:
    """Detect spam content"""
    text_lower = text.lower()
    flagged = []
    
    # Count spam keywords
    for keyword in SPAM_KEYWORDS:
        if keyword in text_lower:
            flagged.append(keyword)
    
    # Calculate score
    score = min(0.99, len(flagged) * 0.15 + 0.1)
    is_spam = len(flagged) >= 2 or score > 0.6
    
    # Check for common spam patterns
    if re.search(r'(?i)(click.*here|buy.*now|act.*now)', text):
        score = min(0.99, score + 0.2)
        is_spam = True
    
    # Multiple exclamation marks or caps
    if text.count('!') > 3 or len([c for c in text if c.isupper()]) / max(len(text), 1) > 0.5:
        score = min(0.99, score + 0.15)
    
    return is_spam, score, flagged

def detect_toxicity(text: str) -> tuple[bool, float, List[str]]:
    """Detect toxic/hateful content"""
    text_lower = text.lower()
    flagged = []
    
    for keyword in TOXIC_KEYWORDS:
        if keyword in text_lower:
            flagged.append(keyword)
    
    score = min(0.99, len(flagged) * 0.25 + 0.05)
    is_toxic = len(flagged) >= 1 and score > 0.5
    
    # Check for aggressive patterns
    if re.search(r'(?i)(you.*stupid|i.*hate.*you|go.*die)', text):
        score = min(0.99, score + 0.3)
        is_toxic = True
    
    return is_toxic, score, flagged

def detect_inappropriate(text: str) -> tuple[bool, float, List[str]]:
    """Detect inappropriate content"""
    text_lower = text.lower()
    flagged = []
    
    for keyword in INAPPROPRIATE_KEYWORDS:
        if keyword in text_lower:
            flagged.append(keyword)
    
    score = min(0.99, len(flagged) * 0.2 + 0.05)
    is_inappropriate = len(flagged) >= 1 and score > 0.4
    
    return is_inappropriate, score, flagged

def moderate_content(text: str, content_id: Optional[str] = None) -> ModerationResult:
    """Main moderation function"""
    start_time = time.time()
    
    # Preprocess
    processed_text = preprocess_text(text)
    
    # Run all detections
    is_spam, spam_score, spam_words = detect_spam(processed_text)
    is_toxic, toxicity_score, toxic_words = detect_toxicity(processed_text)
    is_inappropriate, inappropriate_score, inappropriate_words = detect_inappropriate(processed_text)
    
    # Combine flagged words
    all_flagged = list(set(spam_words + toxic_words + inappropriate_words))
    
    # Overall confidence (average of all scores)
    confidence = (spam_score + toxicity_score + inappropriate_score) / 3
    
    # Recommendation
    if is_toxic:
        recommendation = "REJECT"
    elif is_spam and is_inappropriate:
        recommendation = "REJECT"
    elif is_spam or is_inappropriate:
        recommendation = "REVIEW"
    else:
        recommendation = "APPROVE"
    
    # If confidence is low, always review
    if confidence < 0.3 and not is_toxic:
        recommendation = "APPROVE"
    elif 0.4 <= confidence <= 0.7:
        recommendation = "REVIEW"
    
    processing_time = (time.time() - start_time) * 1000
    
    return ModerationResult(
        content_id=content_id,
        text_preview=text[:100] + "..." if len(text) > 100 else text,
        is_spam=is_spam,
        spam_score=round(spam_score, 3),
        is_toxic=is_toxic,
        toxicity_score=round(toxicity_score, 3),
        is_inappropriate=is_inappropriate,
        inappropriate_score=round(inappropriate_score, 3),
        flagged_words=all_flagged,
        recommendation=recommendation,
        confidence=round(confidence, 3),
        processing_time_ms=round(processing_time, 2)
    )

# ==================== API ENDPOINTS ====================

@app.get("/")
def root():
    return {
        "service": "ModerateAI ML Service",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "moderate": "/api/moderate",
            "batch": "/api/moderate/batch",
            "health": "/health"
        }
    }

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "service": "ml-service"
    }

@app.post("/api/moderate", response_model=ModerationResult)
def moderate_single(input_data: TextInput):
    """
    Moderate a single piece of content
    
    Returns:
    - Spam detection score
    - Toxicity detection score
    - Inappropriate content score
    - Flagged words
    - Recommendation (APPROVE/REVIEW/REJECT)
    """
    try:
        result = moderate_content(input_data.text, input_data.content_id)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Moderation error: {str(e)}")

@app.post("/api/moderate/batch")
def moderate_batch(input_data: BatchInput):
    """
    Moderate multiple pieces of content
    
    Max 100 items per request
    """
    try:
        results = []
        start_time = time.time()
        
        for idx, text in enumerate(input_data.texts):
            result = moderate_content(text, f"batch_{idx}")
            results.append(result.dict())
        
        total_time = (time.time() - start_time) * 1000
        
        return {
            "count": len(results),
            "results": results,
            "total_processing_time_ms": round(total_time, 2),
            "avg_time_per_item_ms": round(total_time / len(results), 2)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch moderation error: {str(e)}")

@app.get("/api/stats")
def get_stats():
    """Get service statistics"""
    return {
        "spam_keywords": len(SPAM_KEYWORDS),
        "toxic_keywords": len(TOXIC_KEYWORDS),
        "inappropriate_keywords": len(INAPPROPRIATE_KEYWORDS),
        "total_patterns": len(SPAM_KEYWORDS) + len(TOXIC_KEYWORDS) + len(INAPPROPRIATE_KEYWORDS),
        "max_batch_size": 100
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)