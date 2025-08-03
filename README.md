# Gappeo Video Interview & Overall Candidate Scoring System

A comprehensive scoring system for evaluating candidates through video interviews and calculating overall hiring recommendations based on multiple assessment stages.

## Features

### 1. Video Interview Scoring Service
Comprehensive video interview evaluation with three main components:

#### a) Cheating Detection
- Analyzes interview transcripts for dishonest behavior indicators
- Detects off-screen glances, scripted responses, typing sounds
- Assigns severity levels (None, Low, Medium, High) with confidence percentages
- Provides detailed explanations and recommendations

#### b) Confidence Evaluation
- Evaluates body language, eye contact, fluency, and professional demeanor
- Scores each aspect on a 0-10 scale
- Identifies strengths and weaknesses
- Provides detailed behavioral observations

#### c) Transcript-Based Technical Evaluation
- Uses same evaluation logic as voice interviews
- Assesses technical skills, communication, and cultural fit
- Follows structured scoring methodology

### 2. Overall Candidate Scoring Service
Calculates final candidate scores across all evaluation stages:

## Scoring Weights

### Video Interview Scoring
- **Transcript Evaluation**: 80%
- **Behavior (Confidence - Cheating Penalty)**: 20%

### Overall Candidate Scoring
- **Test/Assessment**: 5%
- **Voice Interview**: 35%
- **Video Interview**: 60%

## Key Components

### CheatingDetectionOutput
```python
- cheating_indicators: List[str]  # Specific behaviors detected
- confidence_level: float         # 0-100% confidence of cheating
- severity: str                   # None, Low, Medium, High
- explanation: str                # Detailed analysis
- recommendation: str             # How to proceed
```

### OverallConfidenceOutput
```python
- body_language_score: float      # 0-10
- eye_contact_score: float        # 0-10
- fluency_score: float            # 0-10
- professional_demeanor_score: float  # 0-10
- overall_confidence_score: float # Combined score
- strengths: List[str]
- weaknesses: List[str]
- detailed_observations: str
```

### CandidateOverallScore
```python
- test_score: Optional[float]     # 0-100
- voice_score: Optional[float]    # 0-100
- video_score: Optional[float]    # 0-100
- final_score: float              # 0-100
- recommendation: str             # Hiring recommendation
```

## Recommendation Thresholds

### Final Score Ranges
- **85+**: Highly Recommended - Exceptional performance
- **70-84**: Recommended - Strong candidate
- **55-69**: Marginally Recommended - Meets requirements with concerns
- **40-54**: Not Recommended - Below expectations
- **Below 40**: Not Recommended - Significantly below requirements

### Automatic Disqualifications
- High severity cheating with >70% confidence
- Video interview score <40%
- Voice interview score <40%
- Overall confidence score <4.0

## Usage Example

### Video Interview Evaluation
```python
from services.video_interview_scoring_service import evaluate_video_interview_comprehensive

result = await evaluate_video_interview_comprehensive(
    transcript="Interview transcript...",
    job_description="Job requirements...",
    candidate_info="Candidate background...",
    video_metadata={"duration": 3600, "interruptions": 2}
)
```

### Overall Candidate Scoring
```python
from services.candidate_overall_scoring_service import CandidateOverallScoringService

service = CandidateOverallScoringService()
overall_score = service.calculate_overall_score(
    test_score=75.0,
    voice_score=80.0,
    video_score=85.0
)
```

## Requirements

- Python 3.8+
- langchain
- pydantic
- sqlalchemy
- openai (GPT-4)

## Installation

```bash
pip install -r requirements.txt
```

## Architecture

The system uses:
- **LLM-based Analysis**: GPT-4 for intelligent evaluation
- **Structured Output**: Pydantic models for consistent data format
- **Async Processing**: For scalable performance
- **Weighted Scoring**: Configurable weights for different components
- **Comprehensive Logging**: For debugging and monitoring

## Error Handling

- Graceful fallbacks for LLM failures
- Default scores when analysis fails
- Detailed error logging
- Maintains evaluation continuity

## Future Enhancements

- Real-time video analysis integration
- Facial recognition for identity verification
- Advanced behavioral pattern detection
- Multi-language support
- Customizable scoring weights per role