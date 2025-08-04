"""
Simplified API wrapper for video interview analysis
Provides easy-to-use functions for common video analysis tasks
"""

import logging
from typing import Dict, Optional, Any
from dataclasses import dataclass
import asyncio
import json

from services.video_analysis_service import VideoAnalysisService, VideoMetadata
from services.video_interview_scoring_service import VideoInterviewScoringService
from services.candidate_overall_scoring_service import CandidateOverallScoringService

logger = logging.getLogger(__name__)


@dataclass
class QuickVideoAnalysisResult:
    """Simplified result structure for quick analysis"""
    has_cheating_indicators: bool
    cheating_severity: str
    confidence_level: float
    key_issues: list
    recommendation: str
    metadata_summary: dict


class VideoInterviewAPI:
    """
    High-level API for video interview analysis
    """
    
    def __init__(self):
        self.video_analyzer = VideoAnalysisService()
        self.scoring_service = VideoInterviewScoringService()
        self.overall_scorer = CandidateOverallScoringService()
    
    async def quick_cheating_check(
        self, 
        video_path: str
    ) -> QuickVideoAnalysisResult:
        """
        Perform a quick cheating check on a video
        Returns simplified results for immediate action
        """
        try:
            # Extract key metadata quickly
            metadata = await self.video_analyzer.analyze_video_comprehensive(video_path)
            
            # Identify key cheating indicators
            key_issues = []
            cheating_score = 0
            
            # Check typing sounds
            if metadata.audio_anomalies["typing_sounds_detected"]:
                key_issues.append("Typing sounds detected during responses")
                cheating_score += 30
            
            # Check off-screen glances
            off_screen_count = metadata.eye_movement_patterns["off_screen_glances"]
            if off_screen_count > 10:
                key_issues.append(f"Frequent off-screen glances ({off_screen_count} times)")
                cheating_score += 20
            
            # Check for multiple voices
            if metadata.audio_anomalies["background_voices"]:
                key_issues.append("Multiple voices detected")
                cheating_score += 40
            
            # Check response patterns
            long_pauses = metadata.response_patterns.get("unusually_long_pauses", [])
            if len(long_pauses) > 3:
                key_issues.append(f"Multiple long pauses ({len(long_pauses)} instances)")
                cheating_score += 10
            
            # Determine severity
            if cheating_score >= 60:
                severity = "High"
                recommendation = "Requires immediate review - strong cheating indicators"
                has_cheating = True
            elif cheating_score >= 30:
                severity = "Medium"
                recommendation = "Moderate concerns - manual review recommended"
                has_cheating = True
            elif cheating_score >= 10:
                severity = "Low"
                recommendation = "Minor concerns - proceed with caution"
                has_cheating = True
            else:
                severity = "None"
                recommendation = "No significant concerns detected"
                has_cheating = False
            
            # Create summary
            metadata_summary = {
                "duration_minutes": round(metadata.duration_seconds / 60, 1),
                "video_quality": metadata.recording_quality,
                "audio_quality": metadata.audio_quality,
                "typing_detected": metadata.audio_anomalies["typing_sounds_detected"],
                "off_screen_glances": off_screen_count,
                "confidence_issues": metadata.confidence_metrics["fidgeting_instances"]
            }
            
            return QuickVideoAnalysisResult(
                has_cheating_indicators=has_cheating,
                cheating_severity=severity,
                confidence_level=min(cheating_score, 100),
                key_issues=key_issues,
                recommendation=recommendation,
                metadata_summary=metadata_summary
            )
            
        except Exception as e:
            logger.error(f"Quick cheating check failed: {e}")
            raise
    
    async def analyze_confidence_only(
        self, 
        video_path: str
    ) -> Dict[str, Any]:
        """
        Analyze only confidence-related aspects of the video
        Useful for behavioral assessment
        """
        metadata = await self.video_analyzer.analyze_video_comprehensive(video_path)
        
        confidence_report = {
            "overall_assessment": self._assess_confidence_level(metadata),
            "body_language": {
                "posture_changes": metadata.confidence_metrics["posture_changes"],
                "fidgeting": metadata.confidence_metrics["fidgeting_instances"],
                "assessment": self._assess_body_language(metadata)
            },
            "eye_contact": {
                "average_duration": metadata.eye_movement_patterns["average_eye_contact_duration"],
                "off_screen_glances": metadata.eye_movement_patterns["off_screen_glances"],
                "assessment": self._assess_eye_contact(metadata)
            },
            "speech_patterns": {
                "voice_consistency": metadata.confidence_metrics["voice_volume_consistency"],
                "pace_changes": metadata.confidence_metrics["speech_pace_changes"],
                "filler_words": metadata.confidence_metrics["filler_words_frequency"],
                "assessment": self._assess_speech_patterns(metadata)
            },
            "environment": {
                "professional_setup": metadata.environment["professional_setup"],
                "lighting_quality": self._assess_lighting(metadata),
                "stability": metadata.environment["camera_position_stable"],
                "assessment": self._assess_environment(metadata)
            },
            "recommendations": self._generate_confidence_recommendations(metadata)
        }
        
        return confidence_report
    
    def _assess_confidence_level(self, metadata: VideoMetadata) -> str:
        """Assess overall confidence level"""
        score = 10
        
        # Deduct for fidgeting
        if metadata.confidence_metrics["fidgeting_instances"] > 20:
            score -= 3
        elif metadata.confidence_metrics["fidgeting_instances"] > 10:
            score -= 1
        
        # Deduct for poor eye contact
        if metadata.eye_movement_patterns["off_screen_glances"] > 15:
            score -= 2
        
        # Deduct for posture issues
        if metadata.confidence_metrics["posture_changes"] > 10:
            score -= 1
        
        if score >= 8:
            return "High confidence - Professional and composed"
        elif score >= 6:
            return "Moderate confidence - Some nervousness evident"
        elif score >= 4:
            return "Low confidence - Significant nervousness"
        else:
            return "Very low confidence - Extreme nervousness affecting performance"
    
    def _assess_body_language(self, metadata: VideoMetadata) -> str:
        fidgeting = metadata.confidence_metrics["fidgeting_instances"]
        posture = metadata.confidence_metrics["posture_changes"]
        
        if fidgeting < 5 and posture < 5:
            return "Excellent - Calm and composed"
        elif fidgeting < 15 and posture < 10:
            return "Good - Minor nervous gestures"
        elif fidgeting < 25 and posture < 15:
            return "Fair - Noticeable nervousness"
        else:
            return "Poor - Excessive nervous movements"
    
    def _assess_eye_contact(self, metadata: VideoMetadata) -> str:
        avg_contact = metadata.eye_movement_patterns["average_eye_contact_duration"]
        off_screen = metadata.eye_movement_patterns["off_screen_glances"]
        
        if avg_contact > 3 and off_screen < 5:
            return "Excellent - Strong, consistent eye contact"
        elif avg_contact > 2 and off_screen < 10:
            return "Good - Generally maintains eye contact"
        elif avg_contact > 1 and off_screen < 20:
            return "Fair - Intermittent eye contact"
        else:
            return "Poor - Avoids eye contact frequently"
    
    def _assess_speech_patterns(self, metadata: VideoMetadata) -> str:
        filler_freq = metadata.confidence_metrics["filler_words_frequency"]
        
        if filler_freq == "low":
            return "Excellent - Clear and articulate speech"
        elif filler_freq == "moderate":
            return "Good - Occasional filler words"
        else:
            return "Needs improvement - Frequent filler words affecting clarity"
    
    def _assess_lighting(self, metadata: VideoMetadata) -> str:
        changes = metadata.environment["lighting_changes"]
        
        if changes == 0:
            return "Excellent - Consistent professional lighting"
        elif changes <= 1:
            return "Good - Minor lighting variations"
        else:
            return "Poor - Distracting lighting changes"
    
    def _assess_environment(self, metadata: VideoMetadata) -> str:
        if metadata.environment["professional_setup"]:
            return "Professional - Well-prepared interview environment"
        else:
            return "Unprofessional - Distracting or inappropriate background"
    
    def _generate_confidence_recommendations(self, metadata: VideoMetadata) -> list:
        recommendations = []
        
        if metadata.confidence_metrics["fidgeting_instances"] > 15:
            recommendations.append("Practice calming techniques to reduce nervous gestures")
        
        if metadata.eye_movement_patterns["off_screen_glances"] > 10:
            recommendations.append("Maintain better eye contact by looking at the camera")
        
        if metadata.environment["lighting_changes"] > 1:
            recommendations.append("Ensure stable lighting throughout the interview")
        
        if not metadata.environment["professional_setup"]:
            recommendations.append("Use a clean, professional background for interviews")
        
        if metadata.confidence_metrics["filler_words_frequency"] == "high":
            recommendations.append("Practice speaking to reduce filler words")
        
        return recommendations
    
    async def full_video_evaluation(
        self,
        video_path: str,
        job_description: str,
        candidate_info: str,
        transcript: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Perform complete video evaluation including all components
        """
        # Step 1: Extract video metadata
        metadata = await self.video_analyzer.analyze_video_comprehensive(
            video_path, transcript
        )
        
        # Step 2: Perform scoring evaluation
        evaluation = await self.scoring_service.evaluate_video_interview(
            transcript=transcript or metadata.get("transcript", ""),
            job_description=job_description,
            candidate_info=candidate_info,
            video_metadata=metadata.__dict__ if hasattr(metadata, '__dict__') else metadata
        )
        
        # Create comprehensive result
        return {
            "summary": {
                "final_score": evaluation.final_score,
                "recommendation": evaluation.final_recommendation,
                "has_integrity_concerns": evaluation.cheating_detection.severity != "None",
                "confidence_level": evaluation.confidence_evaluation.overall_confidence_score
            },
            "detailed_results": {
                "cheating_analysis": evaluation.cheating_detection.model_dump(),
                "confidence_analysis": evaluation.confidence_evaluation.model_dump(),
                "technical_evaluation": evaluation.transcript_evaluation.model_dump(),
                "score_breakdown": evaluation.score_breakdown
            },
            "metadata": metadata.__dict__ if hasattr(metadata, '__dict__') else metadata,
            "quick_insights": {
                "top_concerns": self._extract_top_concerns(evaluation),
                "positive_indicators": self._extract_positive_indicators(evaluation),
                "action_required": self._determine_action_required(evaluation)
            }
        }
    
    def _extract_top_concerns(self, evaluation) -> list:
        concerns = []
        
        if evaluation.cheating_detection.severity in ["High", "Medium"]:
            concerns.append(f"Potential cheating detected ({evaluation.cheating_detection.severity} severity)")
        
        if evaluation.confidence_evaluation.overall_confidence_score < 5:
            concerns.append("Low confidence affecting interview performance")
        
        if evaluation.transcript_evaluation.final_weighted_score < 50:
            concerns.append("Technical skills below requirements")
        
        return concerns[:3]  # Top 3 concerns
    
    def _extract_positive_indicators(self, evaluation) -> list:
        positives = []
        
        if evaluation.cheating_detection.severity == "None":
            positives.append("No integrity concerns detected")
        
        if evaluation.confidence_evaluation.overall_confidence_score >= 7:
            positives.append("Strong professional presence")
        
        if evaluation.transcript_evaluation.communication_score >= 8:
            positives.append("Excellent communication skills")
        
        if evaluation.transcript_evaluation.final_weighted_score >= 80:
            positives.append("Strong technical competency")
        
        return positives
    
    def _determine_action_required(self, evaluation) -> str:
        if evaluation.cheating_detection.severity == "High":
            return "Immediate review required - integrity concerns"
        elif evaluation.final_score >= 80:
            return "Fast-track to next round"
        elif evaluation.final_score >= 60:
            return "Standard progression to next round"
        elif evaluation.final_score >= 40:
            return "Additional assessment recommended"
        else:
            return "Not recommended for progression"
    
    async def compare_candidates(
        self,
        candidates: list[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Compare multiple candidates based on their video evaluations
        """
        # Sort by final score
        sorted_candidates = sorted(
            candidates, 
            key=lambda x: x.get("evaluation", {}).get("final_score", 0),
            reverse=True
        )
        
        comparison = {
            "ranking": [],
            "top_performer": None,
            "integrity_concerns": [],
            "confidence_leaders": [],
            "technical_leaders": []
        }
        
        for i, candidate in enumerate(sorted_candidates):
            eval_data = candidate.get("evaluation", {})
            
            rank_info = {
                "rank": i + 1,
                "name": candidate.get("name", f"Candidate {i+1}"),
                "final_score": eval_data.get("final_score", 0),
                "recommendation": eval_data.get("final_recommendation", ""),
                "strengths": [],
                "weaknesses": []
            }
            
            # Identify strengths and weaknesses
            if eval_data.get("cheating_detection", {}).get("severity") == "None":
                rank_info["strengths"].append("High integrity")
            else:
                rank_info["weaknesses"].append("Integrity concerns")
                comparison["integrity_concerns"].append(candidate.get("name"))
            
            confidence_score = eval_data.get("confidence_evaluation", {}).get("overall_confidence_score", 0)
            if confidence_score >= 8:
                rank_info["strengths"].append("Excellent confidence")
                comparison["confidence_leaders"].append(candidate.get("name"))
            elif confidence_score < 5:
                rank_info["weaknesses"].append("Low confidence")
            
            technical_score = eval_data.get("transcript_evaluation", {}).get("final_weighted_score", 0)
            if technical_score >= 80:
                rank_info["strengths"].append("Strong technical skills")
                comparison["technical_leaders"].append(candidate.get("name"))
            elif technical_score < 50:
                rank_info["weaknesses"].append("Weak technical skills")
            
            comparison["ranking"].append(rank_info)
        
        if sorted_candidates:
            comparison["top_performer"] = sorted_candidates[0].get("name")
        
        return comparison


# Convenience functions for common use cases
async def quick_video_check(video_path: str) -> QuickVideoAnalysisResult:
    """Quick cheating and integrity check"""
    api = VideoInterviewAPI()
    return await api.quick_cheating_check(video_path)


async def analyze_candidate_confidence(video_path: str) -> Dict[str, Any]:
    """Analyze only confidence aspects"""
    api = VideoInterviewAPI()
    return await api.analyze_confidence_only(video_path)


async def full_candidate_evaluation(
    video_path: str,
    job_description: str,
    candidate_info: str,
    transcript: Optional[str] = None
) -> Dict[str, Any]:
    """Complete candidate evaluation"""
    api = VideoInterviewAPI()
    return await api.full_video_evaluation(
        video_path, job_description, candidate_info, transcript
    )


# FastAPI integration example
def create_video_analysis_endpoints(app):
    """
    Add video analysis endpoints to FastAPI app
    """
    from fastapi import FastAPI, UploadFile, File, HTTPException
    from pydantic import BaseModel
    
    class VideoAnalysisRequest(BaseModel):
        video_url: str
        job_description: str
        candidate_info: str
        transcript: Optional[str] = None
    
    @app.post("/api/v1/video/quick-check")
    async def quick_check_endpoint(file: UploadFile = File(...)):
        """Quick integrity check endpoint"""
        # Save uploaded file temporarily
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name
        
        try:
            result = await quick_video_check(tmp_path)
            return result.__dict__
        finally:
            import os
            os.unlink(tmp_path)
    
    @app.post("/api/v1/video/full-evaluation")
    async def full_evaluation_endpoint(request: VideoAnalysisRequest):
        """Full video evaluation endpoint"""
        try:
            # Download video from URL
            from services.video_analysis_service import analyze_video_from_url
            
            result = await full_candidate_evaluation(
                video_path=request.video_url,
                job_description=request.job_description,
                candidate_info=request.candidate_info,
                transcript=request.transcript
            )
            return result
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    
    return app