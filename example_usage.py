"""
Example usage of the Video Interview Scoring System with comprehensive video analysis
"""

import asyncio
from services.video_analysis_service import analyze_interview_video
from services.video_interview_scoring_service import evaluate_video_interview_comprehensive
from services.candidate_overall_scoring_service import CandidateOverallScoringService
import json


async def main():
    """
    Complete example of analyzing a video interview and calculating scores
    """
    
    # Step 1: Analyze the video to extract all metadata
    print("Step 1: Analyzing video for metadata extraction...")
    video_path = "path/to/interview_video.mp4"
    
    # Optional: If you already have a transcript
    transcript = """
    Interviewer: Can you explain your experience with Python?
    Candidate: [long pause] Uh, yes, I have... let me think... I have about 3 years of experience 
    with Python. I've used it for web development with Django and Flask, and also for data 
    analysis with pandas and numpy.
    
    Interviewer: Great! Can you describe a challenging project you worked on?
    Candidate: [typing sounds in background] Sure, I worked on a distributed system that... 
    [looks off screen] that processed millions of transactions per day using microservices 
    architecture with Kubernetes orchestration.
    """
    
    try:
        # Extract comprehensive video metadata
        video_metadata = await analyze_interview_video(
            video_path=video_path,
            transcript=transcript  # Optional, will be generated if not provided
        )
        
        print("\nVideo Metadata Extracted:")
        print(f"Duration: {video_metadata['duration_seconds']} seconds")
        print(f"Quality: {video_metadata['recording_quality']}")
        print(f"Off-screen glances: {video_metadata['eye_movement_patterns']['off_screen_glances']}")
        print(f"Typing sounds detected: {video_metadata['audio_anomalies']['typing_sounds_detected']}")
        print(f"Confidence score: {video_metadata['confidence_metrics']['fidgeting_instances']} fidgeting instances")
        
        # Step 2: Perform comprehensive video interview scoring
        print("\n\nStep 2: Performing comprehensive video interview evaluation...")
        
        job_description = """
        We are looking for a Senior Python Developer with:
        - 5+ years of Python experience
        - Strong knowledge of web frameworks (Django/Flask)
        - Experience with microservices and Kubernetes
        - Excellent communication skills
        - Team leadership experience
        """
        
        candidate_info = """
        Name: John Doe
        Experience: 3 years Python development
        Education: BS Computer Science
        Previous Role: Python Developer at TechCorp
        """
        
        # Evaluate the video interview with all components
        video_evaluation = await evaluate_video_interview_comprehensive(
            transcript=transcript,
            job_description=job_description,
            candidate_info=candidate_info,
            video_metadata=video_metadata
        )
        
        print("\nVideo Interview Evaluation Results:")
        print(f"Final Score: {video_evaluation['final_score']:.2f}/100")
        print(f"Recommendation: {video_evaluation['final_recommendation']}")
        
        print("\nScore Breakdown:")
        for component, value in video_evaluation['score_breakdown'].items():
            print(f"  {component}: {value}")
        
        print("\nCheating Detection:")
        cheating = video_evaluation['cheating_detection']
        print(f"  Severity: {cheating['severity']}")
        print(f"  Confidence: {cheating['confidence_level']}%")
        if cheating['cheating_indicators']:
            print("  Indicators found:")
            for indicator in cheating['cheating_indicators']:
                print(f"    - {indicator}")
        
        print("\nConfidence Evaluation:")
        confidence = video_evaluation['confidence_evaluation']
        print(f"  Overall Confidence: {confidence['overall_confidence_score']}/10")
        print(f"  Body Language: {confidence['body_language_score']}/10")
        print(f"  Eye Contact: {confidence['eye_contact_score']}/10")
        print(f"  Fluency: {confidence['fluency_score']}/10")
        
        # Step 3: Calculate overall candidate score
        print("\n\nStep 3: Calculating overall candidate score...")
        
        # Example scores from different stages
        test_score = 75.0  # Assessment/test score
        voice_score = 82.0  # Voice interview score
        video_score = video_evaluation['final_score']
        
        scoring_service = CandidateOverallScoringService()
        overall_result = scoring_service.calculate_overall_score(
            test_score=test_score,
            voice_score=voice_score,
            video_score=video_score
        )
        
        print("\nOverall Candidate Evaluation:")
        print(f"Test Score: {test_score}/100 (5% weight)")
        print(f"Voice Interview: {voice_score}/100 (35% weight)")
        print(f"Video Interview: {video_score:.2f}/100 (60% weight)")
        print(f"\nFinal Overall Score: {overall_result.final_score:.2f}/100")
        print(f"Final Recommendation: {overall_result.recommendation}")
        
        # Save results to file
        results = {
            "video_metadata": video_metadata,
            "video_evaluation": video_evaluation,
            "overall_evaluation": overall_result.model_dump()
        }
        
        with open("interview_analysis_results.json", "w") as f:
            json.dump(results, f, indent=2)
        
        print("\n\nComplete results saved to 'interview_analysis_results.json'")
        
    except Exception as e:
        print(f"Error during analysis: {e}")
        raise


# Example: Analyzing video from URL (e.g., S3)
async def analyze_from_url():
    """
    Example of analyzing a video from a URL
    """
    from services.video_analysis_service import analyze_video_from_url
    
    video_url = "https://example.s3.amazonaws.com/interview_123.mp4"
    
    # Extract metadata from video URL
    video_metadata = await analyze_video_from_url(video_url)
    
    # Continue with evaluation as shown above
    # ...


# Example: Processing batch of videos
async def batch_process_videos():
    """
    Example of processing multiple videos in parallel
    """
    video_paths = [
        "video1.mp4",
        "video2.mp4",
        "video3.mp4"
    ]
    
    # Process all videos in parallel
    tasks = [
        analyze_interview_video(path) 
        for path in video_paths
    ]
    
    results = await asyncio.gather(*tasks)
    
    for i, (path, metadata) in enumerate(zip(video_paths, results)):
        print(f"\nVideo {i+1} ({path}):")
        print(f"  Duration: {metadata['duration_seconds']}s")
        print(f"  Cheating indicators: {metadata['audio_anomalies']['typing_sounds_detected']}")
        # ... process results


# Example: Real-time analysis during live interview
async def live_interview_analysis():
    """
    Example of analyzing video segments during a live interview
    """
    # This would integrate with your live video platform (e.g., LiveKit)
    
    # Simulate receiving video segments
    segment_count = 0
    
    while True:  # In real implementation, this would be event-driven
        segment_count += 1
        print(f"\nAnalyzing segment {segment_count}...")
        
        # Get latest video segment (last 30 seconds)
        segment_path = f"segment_{segment_count}.mp4"
        
        # Quick analysis for real-time feedback
        metadata = await analyze_interview_video(segment_path)
        
        # Check for immediate red flags
        if metadata['audio_anomalies']['typing_sounds_detected']:
            print("⚠️  WARNING: Typing sounds detected!")
        
        if metadata['eye_movement_patterns']['off_screen_glances'] > 5:
            print("⚠️  WARNING: Frequent off-screen glances!")
        
        # Wait before next analysis
        await asyncio.sleep(30)


if __name__ == "__main__":
    # Run the main example
    asyncio.run(main())
    
    # Other examples:
    # asyncio.run(analyze_from_url())
    # asyncio.run(batch_process_videos())
    # asyncio.run(live_interview_analysis())