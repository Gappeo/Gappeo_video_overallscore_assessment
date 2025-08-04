# Gappeo Video Interview & Overall Candidate Scoring System

A comprehensive AI-powered system for analyzing video interviews, detecting cheating behaviors, evaluating candidate confidence, and calculating overall hiring recommendations. This system provides deep video analysis capabilities including computer vision, audio processing, and behavioral analysis.

## Features

### 1. Comprehensive Video Analysis Service
Advanced video analysis extracting 50+ metadata parameters:

#### Visual Analysis
- **Eye Movement Tracking**: Off-screen glances, eye contact duration, gaze direction
- **Body Language Analysis**: Posture changes, slouching detection, body lean
- **Gesture Recognition**: Hand movements, fidgeting detection, nervous habits
- **Environment Assessment**: Background stability, lighting quality, professional setup

#### Audio Analysis
- **Typing Sound Detection**: Identifies keyboard sounds during responses
- **Multiple Voice Detection**: Detects background voices or assistance
- **Speech Pattern Analysis**: Silence periods, voice consistency, interruptions
- **Echo/Feedback Detection**: Audio quality issues identification

#### Behavioral Analysis
- **Response Timing**: Pause analysis before technical vs behavioral questions
- **Content Analysis**: Copy-paste detection, scripted response identification
- **Vocabulary Consistency**: Sudden technical depth changes detection
- **Interview Flow Metrics**: Interruptions, connection issues, silence periods

### 2. Video Interview Scoring Service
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

### 3. Overall Candidate Scoring Service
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

## Video Metadata Structure

The system extracts comprehensive metadata from video interviews:

```python
video_metadata = {
    # Basic Information
    "duration_seconds": 3600,
    "recording_quality": "HD",
    "audio_quality": "clear",
    
    # Eye Movement Patterns
    "eye_movement_patterns": {
        "off_screen_glances": 15,
        "average_eye_contact_duration": 2.5,
        "frequent_direction_changes": True
    },
    
    # Audio Anomalies
    "audio_anomalies": {
        "typing_sounds_detected": True,
        "background_voices": False,
        "audio_interruptions": 2,
        "echo_or_feedback": False
    },
    
    # Response Patterns
    "response_patterns": {
        "average_pause_before_technical": 8.5,
        "average_pause_before_behavioral": 3.2,
        "unusually_long_pauses": [
            {"timestamp": 180, "duration": 15, "question_type": "technical"}
        ]
    },
    
    # Visual Indicators
    "visual_indicators": {
        "screen_sharing_detected": False,
        "multiple_monitors_suspected": True,
        "reading_gestures": 3,
        "note_taking_visible": False,
        "phone_usage_detected": False
    },
    
    # Environment
    "environment": {
        "background_changes": 0,
        "lighting_changes": 1,
        "camera_position_stable": True,
        "professional_setup": True
    },
    
    # Interview Flow
    "flow_metrics": {
        "interruptions_by_candidate": 2,
        "interruptions_by_interviewer": 1,
        "connection_issues": 0,
        "total_silence_periods": 3
    },
    
    # Confidence Metrics
    "confidence_metrics": {
        "posture_changes": 8,
        "fidgeting_instances": 12,
        "voice_volume_consistency": "stable",
        "speech_pace_changes": 3,
        "filler_words_frequency": "moderate"
    },
    
    # Content Flags
    "content_flags": {
        "copy_paste_suspected": False,
        "scripted_responses": ["question_3"],
        "knowledge_inconsistencies": [],
        "vocabulary_level_changes": False
    }
}
```

## Usage Examples

### 1. Complete Video Analysis with Metadata Extraction
```python
from services.video_analysis_service import analyze_interview_video

# Extract all metadata from video
metadata = await analyze_interview_video(
    video_path="interview.mp4",
    transcript="Optional transcript..."
)
```

### 2. Video Interview Evaluation with Scoring
```python
from services.video_interview_scoring_service import evaluate_video_interview_comprehensive

result = await evaluate_video_interview_comprehensive(
    transcript="Interview transcript...",
    job_description="Job requirements...",
    candidate_info="Candidate background...",
    video_metadata=metadata  # From step 1
)
```

### 3. Quick Cheating Check
```python
from services.video_interview_api import quick_video_check

# Fast integrity check
result = await quick_video_check("interview.mp4")
print(f"Cheating detected: {result.has_cheating_indicators}")
print(f"Severity: {result.cheating_severity}")
print(f"Issues: {result.key_issues}")
```

### 4. Confidence-Only Analysis
```python
from services.video_interview_api import analyze_candidate_confidence

# Behavioral assessment
confidence_report = await analyze_candidate_confidence("interview.mp4")
print(f"Overall: {confidence_report['overall_assessment']}")
print(f"Eye Contact: {confidence_report['eye_contact']['assessment']}")
print(f"Body Language: {confidence_report['body_language']['assessment']}")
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