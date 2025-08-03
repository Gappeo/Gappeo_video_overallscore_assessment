import logging
from typing import Optional, Dict
from uuid import UUID
from sqlalchemy.ext.asyncio import AsyncSession
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class CandidateOverallScore(BaseModel):
    """Model for candidate's overall evaluation score"""
    test_score: Optional[float] = Field(None, ge=0, le=100, description="Assessment/Test score (0-100)")
    voice_score: Optional[float] = Field(None, ge=0, le=100, description="Voice interview score (0-100)")
    video_score: Optional[float] = Field(None, ge=0, le=100, description="Video interview score (0-100)")
    
    weighted_test_score: float = Field(..., description="Weighted test component (5%)")
    weighted_voice_score: float = Field(..., description="Weighted voice component (35%)")
    weighted_video_score: float = Field(..., description="Weighted video component (60%)")
    
    final_score: float = Field(..., ge=0, le=100, description="Final combined score (0-100)")
    components_available: Dict[str, bool] = Field(..., description="Which components were available for scoring")
    score_breakdown: Dict[str, float] = Field(..., description="Detailed breakdown of all scoring components")
    recommendation: str = Field(..., description="Final hiring recommendation based on overall score")


class CandidateOverallScoringService:
    """Service for calculating overall candidate score across all evaluation stages"""
    
    # Scoring weights
    TEST_WEIGHT = 0.05    # 5% for assessment/test
    VOICE_WEIGHT = 0.35   # 35% for voice interview
    VIDEO_WEIGHT = 0.60   # 60% for video interview
    
    def calculate_overall_score(
        self,
        test_score: Optional[float] = None,
        voice_score: Optional[float] = None,
        video_score: Optional[float] = None
    ) -> CandidateOverallScore:
        """
        Calculate overall candidate score based on available components.
        Weights: 5% test, 35% voice, 60% video
        
        If any component is missing, redistribute its weight proportionally to available components.
        """
        
        # Track which components are available
        components_available = {
            "test": test_score is not None,
            "voice": voice_score is not None,
            "video": video_score is not None
        }
        
        # Count available components
        available_count = sum(components_available.values())
        
        if available_count == 0:
            raise ValueError("At least one scoring component must be provided")
        
        # Calculate adjusted weights based on available components
        if available_count == 3:
            # All components available - use standard weights
            adjusted_test_weight = self.TEST_WEIGHT
            adjusted_voice_weight = self.VOICE_WEIGHT
            adjusted_video_weight = self.VIDEO_WEIGHT
        else:
            # Redistribute weights proportionally
            total_original_weight = 0
            if components_available["test"]:
                total_original_weight += self.TEST_WEIGHT
            if components_available["voice"]:
                total_original_weight += self.VOICE_WEIGHT
            if components_available["video"]:
                total_original_weight += self.VIDEO_WEIGHT
            
            # Scale factor to make weights sum to 1
            scale_factor = 1.0 / total_original_weight if total_original_weight > 0 else 1.0
            
            adjusted_test_weight = self.TEST_WEIGHT * scale_factor if components_available["test"] else 0
            adjusted_voice_weight = self.VOICE_WEIGHT * scale_factor if components_available["voice"] else 0
            adjusted_video_weight = self.VIDEO_WEIGHT * scale_factor if components_available["video"] else 0
        
        # Calculate weighted scores
        weighted_test = (test_score or 0) * adjusted_test_weight
        weighted_voice = (voice_score or 0) * adjusted_voice_weight
        weighted_video = (video_score or 0) * adjusted_video_weight
        
        # Calculate final score
        final_score = weighted_test + weighted_voice + weighted_video
        final_score = min(100, max(0, final_score))  # Ensure within bounds
        
        # Generate recommendation based on final score
        recommendation = self.generate_recommendation(
            final_score,
            components_available,
            test_score,
            voice_score,
            video_score
        )
        
        # Prepare detailed breakdown
        score_breakdown = {
            "test_score": test_score if test_score is not None else "N/A",
            "voice_score": voice_score if voice_score is not None else "N/A",
            "video_score": video_score if video_score is not None else "N/A",
            "adjusted_test_weight": f"{adjusted_test_weight * 100:.1f}%",
            "adjusted_voice_weight": f"{adjusted_voice_weight * 100:.1f}%",
            "adjusted_video_weight": f"{adjusted_video_weight * 100:.1f}%",
            "weighted_test_contribution": weighted_test,
            "weighted_voice_contribution": weighted_voice,
            "weighted_video_contribution": weighted_video
        }
        
        return CandidateOverallScore(
            test_score=test_score,
            voice_score=voice_score,
            video_score=video_score,
            weighted_test_score=weighted_test,
            weighted_voice_score=weighted_voice,
            weighted_video_score=weighted_video,
            final_score=final_score,
            components_available=components_available,
            score_breakdown=score_breakdown,
            recommendation=recommendation
        )
    
    def generate_recommendation(
        self,
        final_score: float,
        components_available: Dict[str, bool],
        test_score: Optional[float],
        voice_score: Optional[float],
        video_score: Optional[float]
    ) -> str:
        """Generate hiring recommendation based on overall score and individual components"""
        
        # Check if critical components are missing
        if not components_available["video"] and components_available["voice"]:
            # Only voice available
            if final_score >= 70:
                return "Conditionally Recommended - Strong voice interview, but video interview required for final decision"
            else:
                return "Not Recommended - Poor performance in voice interview"
        
        if not components_available["voice"] and not components_available["video"]:
            # Only test available
            return "Incomplete Evaluation - Interview stages required for proper assessment"
        
        # Check for red flags in individual components
        if video_score is not None and video_score < 40:
            return "Not Recommended - Poor performance in video interview"
        
        if voice_score is not None and voice_score < 40:
            return "Not Recommended - Poor performance in voice interview"
        
        # Final score based recommendations
        if final_score >= 85:
            return "Highly Recommended - Exceptional performance across all evaluation stages"
        elif final_score >= 70:
            return "Recommended - Strong candidate with good performance overall"
        elif final_score >= 55:
            return "Marginally Recommended - Meets requirements but with some concerns"
        elif final_score >= 40:
            return "Not Recommended - Below expectations in multiple areas"
        else:
            return "Not Recommended - Significantly below requirements"


# Utility function to calculate overall score from database records
async def calculate_candidate_overall_score(
    db: AsyncSession,
    candidate_id: UUID,
    test_score: Optional[float] = None,
    voice_score: Optional[float] = None,
    video_score: Optional[float] = None
) -> Dict:
    """
    Calculate overall candidate score from provided scores.
    Returns a dictionary suitable for database storage.
    """
    
    service = CandidateOverallScoringService()
    
    try:
        result = service.calculate_overall_score(
            test_score=test_score,
            voice_score=voice_score,
            video_score=video_score
        )
        
        return result.model_dump()
        
    except Exception as e:
        logger.error(f"Error calculating overall candidate score: {str(e)}")
        raise


# Function to update candidate's overall score in the hiring process
async def update_candidate_hiring_score(
    db: AsyncSession,
    candidate_id: UUID,
    stage_type: str,
    stage_score: float
) -> Dict:
    """
    Update candidate's score for a specific stage and recalculate overall score.
    This function would typically fetch existing scores and update with new stage score.
    """
    
    # This is a placeholder - in actual implementation, you would:
    # 1. Fetch existing scores from database
    # 2. Update the specific stage score
    # 3. Recalculate overall score
    # 4. Update database with new scores
    
    logger.info(f"Updating {stage_type} score for candidate {candidate_id}: {stage_score}")
    
    # Example implementation structure:
    # existing_scores = await get_candidate_scores(db, candidate_id)
    # 
    # if stage_type == "test":
    #     existing_scores["test_score"] = stage_score
    # elif stage_type == "voice":
    #     existing_scores["voice_score"] = stage_score
    # elif stage_type == "video":
    #     existing_scores["video_score"] = stage_score
    # 
    # overall_score = await calculate_candidate_overall_score(
    #     db,
    #     candidate_id,
    #     existing_scores.get("test_score"),
    #     existing_scores.get("voice_score"),
    #     existing_scores.get("video_score")
    # )
    # 
    # await update_candidate_scores(db, candidate_id, overall_score)
    
    return {"status": "Score updated successfully"}