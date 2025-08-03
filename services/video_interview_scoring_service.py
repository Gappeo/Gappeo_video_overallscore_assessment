import logging
from typing import List, Dict, Optional
from uuid import UUID
from sqlalchemy.ext.asyncio import AsyncSession
from langchain.output_parsers import PydanticOutputParser
from langchain.prompts import ChatPromptTemplate, HumanMessagePromptTemplate
from langchain.schema import BaseMessage, SystemMessage, HumanMessage
from pydantic import BaseModel, Field
from app.services.chat_openai_service import ChatOpenAIService
from app.schemas.ai_output import InterviewEvaluationOutput
from app.helpers.prompt_helper import PromptHelper
import json
import re

logger = logging.getLogger(__name__)


class CheatingDetectionOutput(BaseModel):
    """Model for cheating detection analysis"""
    cheating_indicators: List[str] = Field(..., description="List of specific behaviors that indicate potential cheating")
    confidence_level: float = Field(..., ge=0, le=100, description="Confidence level that cheating occurred (0-100%)")
    severity: str = Field(..., description="Severity level: None, Low, Medium, High")
    explanation: str = Field(..., description="Detailed explanation of the analysis")
    recommendation: str = Field(..., description="Recommendation on how to proceed with this candidate")


class OverallConfidenceOutput(BaseModel):
    """Model for overall confidence evaluation"""
    body_language_score: float = Field(..., ge=0, le=10, description="Score for body language and non-verbal communication")
    eye_contact_score: float = Field(..., ge=0, le=10, description="Score for eye contact and engagement")
    fluency_score: float = Field(..., ge=0, le=10, description="Score for speech fluency and articulation")
    professional_demeanor_score: float = Field(..., ge=0, le=10, description="Score for professional appearance and behavior")
    overall_confidence_score: float = Field(..., ge=0, le=10, description="Combined confidence score")
    strengths: List[str] = Field(..., description="Observed confidence strengths")
    weaknesses: List[str] = Field(..., description="Observed confidence weaknesses")
    detailed_observations: str = Field(..., description="Detailed observations about candidate's confidence")


class VideoInterviewScoringOutput(BaseModel):
    """Combined output for video interview scoring"""
    cheating_detection: CheatingDetectionOutput
    confidence_evaluation: OverallConfidenceOutput
    transcript_evaluation: InterviewEvaluationOutput
    final_score: float = Field(..., ge=0, le=100, description="Final combined score")
    final_recommendation: str = Field(..., description="Final hiring recommendation")
    score_breakdown: Dict[str, float] = Field(..., description="Breakdown of scoring components")


class VideoInterviewScoringService:
    """Service for comprehensive video interview scoring"""
    
    def __init__(self):
        self.llm_service = ChatOpenAIService(model_name="gpt-4o")
    
    async def evaluate_video_interview(
        self,
        transcript: str,
        job_description: str,
        candidate_info: str,
        video_metadata: Optional[Dict] = None
    ) -> VideoInterviewScoringOutput:
        """
        Comprehensive video interview evaluation including:
        1. Cheating detection
        2. Overall confidence assessment
        3. Transcript-based technical evaluation
        """
        try:
            # 1. Perform cheating detection
            cheating_result = await self.detect_cheating(transcript, video_metadata)
            
            # 2. Evaluate overall confidence
            confidence_result = await self.evaluate_confidence(transcript, video_metadata)
            
            # 3. Perform transcript-based evaluation (same as voice)
            transcript_result = await self.evaluate_transcript(transcript, job_description, candidate_info)
            
            # 4. Calculate final score with weighted components
            final_score, score_breakdown = self.calculate_final_score(
                cheating_result,
                confidence_result,
                transcript_result
            )
            
            # 5. Generate final recommendation
            final_recommendation = self.generate_final_recommendation(
                cheating_result,
                confidence_result,
                transcript_result,
                final_score
            )
            
            return VideoInterviewScoringOutput(
                cheating_detection=cheating_result,
                confidence_evaluation=confidence_result,
                transcript_evaluation=transcript_result,
                final_score=final_score,
                final_recommendation=final_recommendation,
                score_breakdown=score_breakdown
            )
            
        except Exception as e:
            logger.error(f"Error in video interview evaluation: {str(e)}")
            raise
    
    async def detect_cheating(
        self,
        transcript: str,
        video_metadata: Optional[Dict] = None
    ) -> CheatingDetectionOutput:
        """Detect potential cheating behaviors in video interview"""
        
        parser = PydanticOutputParser(pydantic_object=CheatingDetectionOutput)
        
        system_prompt = """You are an expert at detecting cheating and dishonest behavior in video interviews.
        
        Analyze the interview transcript and any available metadata to identify potential cheating indicators such as:
        - Looking off-screen frequently (suggesting reading from notes or getting help)
        - Long pauses before answering technical questions
        - Sudden changes in vocabulary or technical depth
        - Responses that sound scripted or copied
        - Inconsistent knowledge levels across similar topics
        - Evidence of someone else speaking or helping
        - Typing sounds during verbal responses
        - Responses that don't match the question asked
        
        Be fair but thorough in your analysis. Consider that some behaviors might have innocent explanations.
        
        {format_instructions}"""
        
        human_prompt = f"""Analyze this video interview for potential cheating:
        
        Interview Transcript:
        {transcript}
        
        Video Metadata:
        {json.dumps(video_metadata) if video_metadata else "Not available"}
        
        Provide a detailed analysis of any cheating indicators found."""
        
        messages = [
            SystemMessage(content=system_prompt.format(format_instructions=parser.get_format_instructions())),
            HumanMessage(content=human_prompt)
        ]
        
        try:
            response = await self.llm_service.send(messages)
            return parser.parse(response)
        except Exception as e:
            logger.error(f"Error in cheating detection: {str(e)}")
            # Return a default response if analysis fails
            return CheatingDetectionOutput(
                cheating_indicators=[],
                confidence_level=0.0,
                severity="None",
                explanation="Unable to perform cheating analysis",
                recommendation="Proceed with normal evaluation"
            )
    
    async def evaluate_confidence(
        self,
        transcript: str,
        video_metadata: Optional[Dict] = None
    ) -> OverallConfidenceOutput:
        """Evaluate candidate's overall confidence from video interview"""
        
        parser = PydanticOutputParser(pydantic_object=OverallConfidenceOutput)
        
        system_prompt = """You are an expert at evaluating candidate confidence and presence in video interviews.
        
        Analyze the interview to assess:
        1. Body Language: Posture, gestures, nervous habits
        2. Eye Contact: Looking at camera, avoiding eye contact, looking away frequently
        3. Speech Fluency: Pace, filler words, pauses, articulation
        4. Professional Demeanor: Appearance, background, overall presentation
        
        Consider both verbal and non-verbal cues mentioned in the transcript or metadata.
        
        {format_instructions}"""
        
        human_prompt = f"""Evaluate the candidate's confidence in this video interview:
        
        Interview Transcript:
        {transcript}
        
        Video Metadata:
        {json.dumps(video_metadata) if video_metadata else "Not available"}
        
        Provide detailed scores and observations for each confidence aspect."""
        
        messages = [
            SystemMessage(content=system_prompt.format(format_instructions=parser.get_format_instructions())),
            HumanMessage(content=human_prompt)
        ]
        
        try:
            response = await self.llm_service.send(messages)
            return parser.parse(response)
        except Exception as e:
            logger.error(f"Error in confidence evaluation: {str(e)}")
            # Return default scores if analysis fails
            return OverallConfidenceOutput(
                body_language_score=5.0,
                eye_contact_score=5.0,
                fluency_score=5.0,
                professional_demeanor_score=5.0,
                overall_confidence_score=5.0,
                strengths=[],
                weaknesses=[],
                detailed_observations="Unable to perform confidence analysis"
            )
    
    async def evaluate_transcript(
        self,
        transcript: str,
        job_description: str,
        candidate_info: str
    ) -> InterviewEvaluationOutput:
        """Evaluate transcript using same logic as voice interviews"""
        try:
            # Use the same evaluation logic as voice calls
            evaluate_parser = PydanticOutputParser(pydantic_object=InterviewEvaluationOutput)
            
            # Use the same prompt template as voice calls
            evaluate_prompt_template = PromptHelper.evaluate_voice_call()
            evaluate_prompt = evaluate_prompt_template.format_prompt(
                transcript=transcript,
                job_description=job_description,
                candidate_info=candidate_info,
                format_instructions=evaluate_parser.get_format_instructions()
            )
            
            # Call the model
            evaluate_result_text = await self.llm_service.send(evaluate_prompt.to_messages())
            
            # Parse into Pydantic model
            evaluate_result = evaluate_parser.parse(evaluate_result_text)
            
            return evaluate_result
            
        except Exception as e:
            logger.error(f"Error evaluating transcript: {str(e)}")
            raise
    
    def calculate_final_score(
        self,
        cheating_result: CheatingDetectionOutput,
        confidence_result: OverallConfidenceOutput,
        transcript_result: InterviewEvaluationOutput
    ) -> tuple[float, Dict[str, float]]:
        """
        Calculate final score with weighted components:
        - Transcript evaluation: 80%
        - Behavior (confidence + cheating): 20%
        """
        
        # Base scores
        transcript_score = transcript_result.final_weighted_score
        confidence_score = confidence_result.overall_confidence_score * 10  # Convert to 0-100
        
        # Calculate cheating penalty
        cheating_penalty = 0
        if cheating_result.severity == "High":
            cheating_penalty = min(cheating_result.confidence_level, 100)
        elif cheating_result.severity == "Medium":
            cheating_penalty = min(cheating_result.confidence_level * 0.5, 50)
        elif cheating_result.severity == "Low":
            cheating_penalty = min(cheating_result.confidence_level * 0.25, 25)
        
        # Calculate behavior score (confidence minus cheating penalty)
        behavior_score = max(0, confidence_score - cheating_penalty)
        
        # Weight components: 80% transcript, 20% behavior
        weighted_transcript = transcript_score * 0.8
        weighted_behavior = behavior_score * 0.2
        
        # Calculate final score
        final_score = weighted_transcript + weighted_behavior
        
        # Ensure score is within bounds
        final_score = min(100, max(0, final_score))
        
        score_breakdown = {
            "transcript_component": weighted_transcript,
            "behavior_component": weighted_behavior,
            "confidence_score": confidence_score,
            "cheating_penalty": cheating_penalty,
            "final_score": final_score
        }
        
        return final_score, score_breakdown
    
    def generate_final_recommendation(
        self,
        cheating_result: CheatingDetectionOutput,
        confidence_result: OverallConfidenceOutput,
        transcript_result: InterviewEvaluationOutput,
        final_score: float
    ) -> str:
        """Generate final hiring recommendation based on all components"""
        
        # Automatic disqualification for high cheating confidence
        if cheating_result.severity == "High" and cheating_result.confidence_level > 70:
            return "Not Recommended - Strong indicators of dishonest behavior during interview"
        
        # Check individual component thresholds
        if transcript_result.final_weighted_score < 50:
            return "Not Recommended - Insufficient technical skills for the role"
        
        if confidence_result.overall_confidence_score < 4:
            return "Not Recommended - Lacks confidence and professional presence"
        
        # Final score based recommendation
        if final_score >= 80:
            return "Highly Recommended - Excellent technical skills, strong confidence, and no integrity concerns"
        elif final_score >= 65:
            if cheating_result.severity in ["Low", "None"]:
                return "Recommended - Good fit for the role with minor areas for improvement"
            else:
                return "Recommended with Caution - Good skills but some integrity concerns to investigate"
        elif final_score >= 50:
            return "Marginally Recommended - Meets minimum requirements but has significant gaps"
        else:
            return "Not Recommended - Does not meet the requirements for this role"


# Utility function to be used by video_call_service
async def evaluate_video_interview_comprehensive(
    transcript: str,
    job_description: str,
    candidate_info: str,
    video_metadata: Optional[Dict] = None
) -> Dict:
    """
    Main entry point for video interview evaluation
    Returns a dictionary suitable for storing in the database
    """
    service = VideoInterviewScoringService()
    
    try:
        result = await service.evaluate_video_interview(
            transcript=transcript,
            job_description=job_description,
            candidate_info=candidate_info,
            video_metadata=video_metadata
        )
        
        # Convert to dictionary for database storage
        return {
            "cheating_detection": result.cheating_detection.model_dump(),
            "confidence_evaluation": result.confidence_evaluation.model_dump(),
            "transcript_evaluation": result.transcript_evaluation.model_dump(),
            "final_score": result.final_score,
            "final_recommendation": result.final_recommendation,
            "score_breakdown": result.score_breakdown,
            "evaluation_type": "comprehensive_video_interview"
        }
        
    except Exception as e:
        logger.error(f"Error in comprehensive video evaluation: {str(e)}")
        # Return a basic evaluation if comprehensive fails
        return {
            "error": str(e),
            "evaluation_type": "fallback",
            "final_score": 0,
            "final_recommendation": "Unable to evaluate - technical error"
        }