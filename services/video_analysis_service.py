import cv2
import numpy as np
import mediapipe as mp
import librosa
import soundfile as sf
from typing import Dict, List, Tuple, Optional, Any
import logging
from dataclasses import dataclass, asdict
from datetime import datetime
import json
import whisper
from collections import defaultdict
import re
import asyncio
from concurrent.futures import ThreadPoolExecutor
import speech_recognition as sr
from pydub import AudioSegment
from pydub.silence import detect_silence
import dlib
from scipy import signal
import webrtcvad
import wave
import contextlib

logger = logging.getLogger(__name__)


@dataclass
class VideoMetadata:
    """Complete video metadata structure for interview analysis"""
    # Basic Information
    duration_seconds: float
    recording_quality: str
    audio_quality: str
    
    # Behavioral Indicators
    eye_movement_patterns: Dict[str, Any]
    
    # Technical Anomalies
    audio_anomalies: Dict[str, Any]
    
    # Response Timing
    response_patterns: Dict[str, Any]
    
    # Visual Behavior
    visual_indicators: Dict[str, Any]
    
    # Environment Analysis
    environment: Dict[str, Any]
    
    # Interview Flow
    flow_metrics: Dict[str, Any]
    
    # Confidence Indicators
    confidence_metrics: Dict[str, Any]
    
    # Content Analysis
    content_flags: Dict[str, Any]


class VideoAnalysisService:
    """Comprehensive service for analyzing video interviews"""
    
    def __init__(self):
        # Initialize MediaPipe solutions
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_pose = mp.solutions.pose
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Initialize face detector
        self.face_detector = dlib.get_frontal_face_detector()
        self.face_predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
        
        # Initialize Whisper for audio transcription
        self.whisper_model = whisper.load_model("base")
        
        # Voice Activity Detector
        self.vad = webrtcvad.Vad()
        self.vad.set_mode(3)  # Most aggressive mode
        
        # Thread pool for parallel processing
        self.executor = ThreadPoolExecutor(max_workers=4)
        
    async def analyze_video_comprehensive(
        self, 
        video_path: str,
        transcript: Optional[str] = None
    ) -> VideoMetadata:
        """
        Perform comprehensive video analysis to extract all metadata parameters
        """
        logger.info(f"Starting comprehensive video analysis for: {video_path}")
        
        # Extract basic video information
        basic_info = await self._extract_basic_info(video_path)
        
        # Process video and audio separately for efficiency
        video_task = asyncio.create_task(self._analyze_video_stream(video_path))
        audio_task = asyncio.create_task(self._analyze_audio_stream(video_path))
        
        # Wait for both analyses to complete
        video_results, audio_results = await asyncio.gather(video_task, audio_task)
        
        # Analyze transcript if provided
        content_analysis = await self._analyze_transcript_content(
            transcript or audio_results.get("transcript", "")
        )
        
        # Combine all results into VideoMetadata
        metadata = VideoMetadata(
            duration_seconds=basic_info["duration"],
            recording_quality=basic_info["quality"],
            audio_quality=audio_results["quality"],
            eye_movement_patterns=video_results["eye_patterns"],
            audio_anomalies=audio_results["anomalies"],
            response_patterns=self._calculate_response_patterns(
                video_results, audio_results, content_analysis
            ),
            visual_indicators=video_results["visual_indicators"],
            environment=video_results["environment"],
            flow_metrics=self._calculate_flow_metrics(video_results, audio_results),
            confidence_metrics=self._calculate_confidence_metrics(
                video_results, audio_results
            ),
            content_flags=content_analysis
        )
        
        return metadata
    
    async def _extract_basic_info(self, video_path: str) -> Dict[str, Any]:
        """Extract basic video information"""
        cap = cv2.VideoCapture(video_path)
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        duration = frame_count / fps if fps > 0 else 0
        
        # Determine quality based on resolution
        quality = "HD" if height >= 720 else "SD"
        
        cap.release()
        
        return {
            "duration": duration,
            "quality": quality,
            "fps": fps,
            "resolution": f"{int(width)}x{int(height)}"
        }
    
    async def _analyze_video_stream(self, video_path: str) -> Dict[str, Any]:
        """Analyze video stream for visual behaviors and environment"""
        cap = cv2.VideoCapture(video_path)
        
        # Initialize tracking variables
        eye_tracking_data = []
        posture_data = []
        gesture_data = []
        environment_data = []
        frame_count = 0
        
        # Initialize MediaPipe
        with self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        ) as face_mesh, \
        self.mp_pose.Pose(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        ) as pose, \
        self.mp_hands.Hands(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        ) as hands:
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Process every 5th frame for efficiency
                if frame_count % 5 == 0:
                    # Convert to RGB
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    
                    # Face mesh analysis
                    face_results = face_mesh.process(rgb_frame)
                    if face_results.multi_face_landmarks:
                        eye_data = self._analyze_eye_movement(
                            face_results.multi_face_landmarks[0]
                        )
                        eye_tracking_data.append(eye_data)
                    
                    # Pose analysis
                    pose_results = pose.process(rgb_frame)
                    if pose_results.pose_landmarks:
                        posture = self._analyze_posture(pose_results.pose_landmarks)
                        posture_data.append(posture)
                    
                    # Hand gesture analysis
                    hand_results = hands.process(rgb_frame)
                    if hand_results.multi_hand_landmarks:
                        gestures = self._analyze_hand_gestures(
                            hand_results.multi_hand_landmarks
                        )
                        gesture_data.append(gestures)
                    
                    # Environment analysis
                    env_analysis = self._analyze_environment(frame)
                    environment_data.append(env_analysis)
        
        cap.release()
        
        # Process collected data
        return {
            "eye_patterns": self._process_eye_tracking_data(eye_tracking_data),
            "visual_indicators": self._process_visual_indicators(
                eye_tracking_data, gesture_data
            ),
            "environment": self._process_environment_data(environment_data),
            "posture_data": posture_data,
            "gesture_data": gesture_data
        }
    
    def _analyze_eye_movement(self, face_landmarks) -> Dict[str, Any]:
        """Analyze eye movement patterns from face landmarks"""
        # Key eye landmarks
        left_eye_indices = [33, 133, 157, 158, 159, 160, 161, 163]
        right_eye_indices = [362, 263, 387, 388, 389, 390, 391, 393]
        
        # Calculate eye center positions
        left_eye_center = self._calculate_landmark_center(
            face_landmarks, left_eye_indices
        )
        right_eye_center = self._calculate_landmark_center(
            face_landmarks, right_eye_indices
        )
        
        # Calculate gaze direction
        gaze_direction = self._estimate_gaze_direction(
            face_landmarks, left_eye_center, right_eye_center
        )
        
        # Detect if looking off-screen
        off_screen = abs(gaze_direction["horizontal"]) > 0.3
        
        return {
            "timestamp": datetime.now().timestamp(),
            "gaze_direction": gaze_direction,
            "off_screen": off_screen,
            "eye_contact": not off_screen and abs(gaze_direction["vertical"]) < 0.2
        }
    
    def _calculate_landmark_center(self, landmarks, indices: List[int]) -> Tuple[float, float]:
        """Calculate center point of multiple landmarks"""
        x_coords = [landmarks.landmark[i].x for i in indices]
        y_coords = [landmarks.landmark[i].y for i in indices]
        return (sum(x_coords) / len(x_coords), sum(y_coords) / len(y_coords))
    
    def _estimate_gaze_direction(
        self, 
        landmarks, 
        left_eye_center: Tuple[float, float],
        right_eye_center: Tuple[float, float]
    ) -> Dict[str, float]:
        """Estimate gaze direction from eye positions"""
        # Simplified gaze estimation based on eye position relative to face center
        nose_tip = landmarks.landmark[1]
        
        # Calculate horizontal gaze
        eye_center_x = (left_eye_center[0] + right_eye_center[0]) / 2
        horizontal_gaze = eye_center_x - nose_tip.x
        
        # Calculate vertical gaze
        eye_center_y = (left_eye_center[1] + right_eye_center[1]) / 2
        vertical_gaze = eye_center_y - nose_tip.y
        
        return {
            "horizontal": horizontal_gaze,
            "vertical": vertical_gaze
        }
    
    def _analyze_posture(self, pose_landmarks) -> Dict[str, Any]:
        """Analyze posture from pose landmarks"""
        # Key landmarks for posture analysis
        left_shoulder = pose_landmarks.landmark[11]
        right_shoulder = pose_landmarks.landmark[12]
        left_hip = pose_landmarks.landmark[23]
        right_hip = pose_landmarks.landmark[24]
        
        # Calculate shoulder angle
        shoulder_angle = self._calculate_angle(
            left_shoulder, right_shoulder, vertical=True
        )
        
        # Calculate body lean
        shoulder_center_x = (left_shoulder.x + right_shoulder.x) / 2
        hip_center_x = (left_hip.x + right_hip.x) / 2
        body_lean = shoulder_center_x - hip_center_x
        
        return {
            "timestamp": datetime.now().timestamp(),
            "shoulder_angle": shoulder_angle,
            "body_lean": body_lean,
            "slouching": shoulder_angle > 15,  # Threshold for slouching
            "leaning": abs(body_lean) > 0.1
        }
    
    def _calculate_angle(self, point1, point2, vertical: bool = False) -> float:
        """Calculate angle between two points"""
        if vertical:
            return abs(np.degrees(np.arctan2(point2.y - point1.y, point2.x - point1.x)))
        else:
            return abs(np.degrees(np.arctan2(point2.x - point1.x, point2.y - point1.y)))
    
    def _analyze_hand_gestures(self, hand_landmarks_list) -> Dict[str, Any]:
        """Analyze hand gestures for nervousness indicators"""
        gesture_data = {
            "timestamp": datetime.now().timestamp(),
            "hands_visible": len(hand_landmarks_list),
            "gestures": []
        }
        
        for hand_landmarks in hand_landmarks_list:
            # Analyze hand movement patterns
            hand_movement = self._calculate_hand_movement(hand_landmarks)
            gesture_data["gestures"].append(hand_movement)
        
        return gesture_data
    
    def _calculate_hand_movement(self, hand_landmarks) -> Dict[str, Any]:
        """Calculate hand movement characteristics"""
        # Get wrist position as reference
        wrist = hand_landmarks.landmark[0]
        
        # Calculate average finger distance from wrist
        finger_tips = [4, 8, 12, 16, 20]  # Finger tip landmarks
        avg_distance = sum(
            np.sqrt(
                (hand_landmarks.landmark[i].x - wrist.x)**2 + 
                (hand_landmarks.landmark[i].y - wrist.y)**2
            )
            for i in finger_tips
        ) / len(finger_tips)
        
        return {
            "position": {"x": wrist.x, "y": wrist.y},
            "spread": avg_distance,
            "fidgeting": avg_distance > 0.2  # Threshold for fidgeting
        }
    
    def _analyze_environment(self, frame) -> Dict[str, Any]:
        """Analyze environmental factors in the frame"""
        # Convert to grayscale for analysis
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Calculate brightness
        brightness = np.mean(gray)
        
        # Detect edges for background complexity
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        
        # Detect faces to check for multiple people
        faces = self.face_detector(gray)
        
        return {
            "timestamp": datetime.now().timestamp(),
            "brightness": brightness,
            "edge_density": edge_density,
            "multiple_faces": len(faces) > 1,
            "face_count": len(faces)
        }
    
    async def _analyze_audio_stream(self, video_path: str) -> Dict[str, Any]:
        """Analyze audio stream for anomalies and quality"""
        # Extract audio from video
        audio_path = video_path.replace('.mp4', '_audio.wav')
        self._extract_audio(video_path, audio_path)
        
        # Load audio
        audio, sr = librosa.load(audio_path, sr=16000)
        
        # Perform various audio analyses
        quality_analysis = self._analyze_audio_quality(audio, sr)
        anomaly_detection = await self._detect_audio_anomalies(audio, sr)
        voice_activity = self._analyze_voice_activity(audio_path)
        transcription = await self._transcribe_audio(audio_path)
        
        return {
            "quality": quality_analysis["overall_quality"],
            "anomalies": anomaly_detection,
            "voice_activity": voice_activity,
            "transcript": transcription,
            "quality_details": quality_analysis
        }
    
    def _extract_audio(self, video_path: str, audio_path: str):
        """Extract audio from video file"""
        audio = AudioSegment.from_file(video_path)
        audio.export(audio_path, format="wav")
    
    def _analyze_audio_quality(self, audio: np.ndarray, sr: int) -> Dict[str, Any]:
        """Analyze audio quality metrics"""
        # Calculate SNR (Signal-to-Noise Ratio)
        signal_power = np.mean(audio**2)
        noise_power = np.mean(audio[:int(0.1 * sr)]**2)  # First 0.1s as noise baseline
        snr = 10 * np.log10(signal_power / noise_power) if noise_power > 0 else 0
        
        # Detect clipping
        clipping_ratio = np.sum(np.abs(audio) > 0.95) / len(audio)
        
        # Calculate overall quality
        if snr > 20 and clipping_ratio < 0.01:
            quality = "clear"
        elif snr > 10 and clipping_ratio < 0.05:
            quality = "moderate"
        else:
            quality = "poor"
        
        return {
            "overall_quality": quality,
            "snr": snr,
            "clipping_ratio": clipping_ratio
        }
    
    async def _detect_audio_anomalies(
        self, 
        audio: np.ndarray, 
        sr: int
    ) -> Dict[str, Any]:
        """Detect various audio anomalies"""
        anomalies = {
            "typing_sounds_detected": False,
            "background_voices": False,
            "audio_interruptions": 0,
            "echo_or_feedback": False
        }
        
        # Detect typing sounds (high-frequency transients)
        typing_detection = self._detect_typing_sounds(audio, sr)
        anomalies["typing_sounds_detected"] = typing_detection["detected"]
        anomalies["typing_timestamps"] = typing_detection["timestamps"]
        
        # Detect background voices
        voice_detection = await self._detect_multiple_voices(audio, sr)
        anomalies["background_voices"] = voice_detection["multiple_speakers"]
        anomalies["speaker_count"] = voice_detection["speaker_count"]
        
        # Detect audio interruptions
        silence_detection = self._detect_silence_periods(audio, sr)
        anomalies["audio_interruptions"] = silence_detection["interruption_count"]
        anomalies["silence_periods"] = silence_detection["periods"]
        
        # Detect echo/feedback
        echo_detection = self._detect_echo(audio, sr)
        anomalies["echo_or_feedback"] = echo_detection["detected"]
        
        return anomalies
    
    def _detect_typing_sounds(
        self, 
        audio: np.ndarray, 
        sr: int
    ) -> Dict[str, Any]:
        """Detect keyboard typing sounds in audio"""
        # High-pass filter to isolate high frequencies
        sos = signal.butter(10, 4000, 'hp', fs=sr, output='sos')
        filtered = signal.sosfilt(sos, audio)
        
        # Detect transients
        onset_frames = librosa.onset.onset_detect(
            y=filtered, sr=sr, units='time', backtrack=False
        )
        
        # Typing sounds have specific characteristics
        typing_candidates = []
        for onset in onset_frames:
            start_idx = int(onset * sr)
            end_idx = min(start_idx + int(0.05 * sr), len(filtered))
            segment = filtered[start_idx:end_idx]
            
            # Check for sharp attack and quick decay
            if len(segment) > 0:
                attack_time = np.argmax(np.abs(segment)) / sr
                if attack_time < 0.01:  # Very quick attack
                    typing_candidates.append(onset)
        
        # Cluster nearby detections
        clusters = self._cluster_timestamps(typing_candidates, threshold=0.5)
        
        return {
            "detected": len(clusters) > 5,  # More than 5 typing events
            "timestamps": clusters,
            "count": len(clusters)
        }
    
    def _cluster_timestamps(
        self, 
        timestamps: List[float], 
        threshold: float = 0.5
    ) -> List[float]:
        """Cluster nearby timestamps"""
        if not timestamps:
            return []
        
        clusters = []
        current_cluster = [timestamps[0]]
        
        for ts in timestamps[1:]:
            if ts - current_cluster[-1] < threshold:
                current_cluster.append(ts)
            else:
                clusters.append(np.mean(current_cluster))
                current_cluster = [ts]
        
        if current_cluster:
            clusters.append(np.mean(current_cluster))
        
        return clusters
    
    async def _detect_multiple_voices(
        self, 
        audio: np.ndarray, 
        sr: int
    ) -> Dict[str, Any]:
        """Detect multiple speakers in audio"""
        # This is simplified - in production, use speaker diarization
        # Using energy-based voice activity detection
        
        # Split audio into segments
        segment_length = int(sr * 2)  # 2-second segments
        segments = [
            audio[i:i+segment_length] 
            for i in range(0, len(audio), segment_length)
        ]
        
        # Analyze each segment for voice characteristics
        voice_characteristics = []
        for segment in segments:
            if len(segment) > sr * 0.5:  # At least 0.5 seconds
                # Extract MFCC features
                mfcc = librosa.feature.mfcc(y=segment, sr=sr, n_mfcc=13)
                voice_characteristics.append(np.mean(mfcc, axis=1))
        
        # Cluster voice characteristics
        if len(voice_characteristics) > 5:
            # Simple clustering based on distance
            distances = []
            for i in range(len(voice_characteristics)-1):
                dist = np.linalg.norm(
                    voice_characteristics[i] - voice_characteristics[i+1]
                )
                distances.append(dist)
            
            # High variance in distances suggests multiple speakers
            variance = np.var(distances)
            multiple_speakers = variance > 50  # Threshold
        else:
            multiple_speakers = False
        
        return {
            "multiple_speakers": multiple_speakers,
            "speaker_count": 2 if multiple_speakers else 1
        }
    
    def _detect_silence_periods(
        self, 
        audio: np.ndarray, 
        sr: int
    ) -> Dict[str, Any]:
        """Detect silence periods in audio"""
        # Convert to AudioSegment for silence detection
        audio_segment = AudioSegment(
            audio.tobytes(),
            frame_rate=sr,
            sample_width=audio.dtype.itemsize,
            channels=1
        )
        
        # Detect silence
        silence_thresh = -40  # dB
        min_silence_len = 1000  # ms
        
        silence_periods = detect_silence(
            audio_segment,
            min_silence_len=min_silence_len,
            silence_thresh=silence_thresh
        )
        
        # Convert to seconds
        silence_periods_sec = [
            (start/1000, end/1000) for start, end in silence_periods
        ]
        
        # Count interruptions (silence in the middle of speech)
        interruptions = [
            period for period in silence_periods_sec
            if period[0] > 5 and period[1] < len(audio)/sr - 5
        ]
        
        return {
            "interruption_count": len(interruptions),
            "periods": silence_periods_sec,
            "total_silence_duration": sum(
                end - start for start, end in silence_periods_sec
            )
        }
    
    def _detect_echo(self, audio: np.ndarray, sr: int) -> Dict[str, Any]:
        """Detect echo or feedback in audio"""
        # Calculate autocorrelation
        autocorr = np.correlate(audio, audio, mode='full')
        autocorr = autocorr[len(autocorr)//2:]
        
        # Normalize
        autocorr = autocorr / autocorr[0]
        
        # Look for peaks in autocorrelation (echo indicators)
        # Ignore the first 0.1 seconds
        start_idx = int(0.1 * sr)
        peaks, _ = signal.find_peaks(
            autocorr[start_idx:], 
            height=0.3, 
            distance=int(0.05 * sr)
        )
        
        return {
            "detected": len(peaks) > 2,
            "echo_count": len(peaks),
            "echo_delays": [peak / sr for peak in peaks]
        }
    
    def _analyze_voice_activity(self, audio_path: str) -> Dict[str, Any]:
        """Analyze voice activity patterns"""
        with contextlib.closing(wave.open(audio_path, 'rb')) as wf:
            sample_rate = wf.getframerate()
            pcm_data = wf.readframes(wf.getnframes())
        
        # Frame duration in ms
        frame_duration_ms = 30
        frame_size = int(sample_rate * frame_duration_ms / 1000) * 2
        
        # Analyze frames
        voiced_frames = 0
        total_frames = 0
        
        for i in range(0, len(pcm_data), frame_size):
            frame = pcm_data[i:i + frame_size]
            if len(frame) < frame_size:
                break
            
            is_speech = self.vad.is_speech(frame, sample_rate)
            if is_speech:
                voiced_frames += 1
            total_frames += 1
        
        voice_ratio = voiced_frames / total_frames if total_frames > 0 else 0
        
        return {
            "voice_activity_ratio": voice_ratio,
            "total_speaking_time": (voiced_frames * frame_duration_ms) / 1000,
            "total_duration": (total_frames * frame_duration_ms) / 1000
        }
    
    async def _transcribe_audio(self, audio_path: str) -> str:
        """Transcribe audio using Whisper"""
        try:
            result = self.whisper_model.transcribe(audio_path)
            return result["text"]
        except Exception as e:
            logger.error(f"Transcription error: {e}")
            return ""
    
    async def _analyze_transcript_content(
        self, 
        transcript: str
    ) -> Dict[str, Any]:
        """Analyze transcript for content flags"""
        content_flags = {
            "copy_paste_suspected": False,
            "scripted_responses": [],
            "knowledge_inconsistencies": [],
            "vocabulary_level_changes": False
        }
        
        if not transcript:
            return content_flags
        
        # Split into sentences
        sentences = re.split(r'[.!?]+', transcript)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        # Analyze each sentence
        sentence_analysis = []
        for i, sentence in enumerate(sentences):
            analysis = {
                "index": i,
                "length": len(sentence.split()),
                "complexity": self._calculate_sentence_complexity(sentence),
                "technical_terms": self._extract_technical_terms(sentence),
                "formality": self._calculate_formality_score(sentence)
            }
            sentence_analysis.append(analysis)
        
        # Detect patterns
        content_flags["copy_paste_suspected"] = self._detect_copy_paste_patterns(
            sentence_analysis
        )
        content_flags["scripted_responses"] = self._detect_scripted_responses(
            sentence_analysis
        )
        content_flags["vocabulary_level_changes"] = self._detect_vocabulary_changes(
            sentence_analysis
        )
        
        return content_flags
    
    def _calculate_sentence_complexity(self, sentence: str) -> float:
        """Calculate sentence complexity score"""
        words = sentence.split()
        
        # Factors: word count, average word length, punctuation
        word_count = len(words)
        avg_word_length = np.mean([len(word) for word in words]) if words else 0
        punctuation_count = sum(1 for char in sentence if char in ',:;')
        
        complexity = (
            word_count * 0.3 + 
            avg_word_length * 0.5 + 
            punctuation_count * 0.2
        )
        
        return complexity
    
    def _extract_technical_terms(self, sentence: str) -> List[str]:
        """Extract technical terms from sentence"""
        # Simplified - in production, use domain-specific dictionaries
        technical_patterns = [
            r'\b(?:API|SDK|ML|AI|IoT|SaaS|REST|JSON|XML|SQL)\b',
            r'\b(?:algorithm|framework|architecture|implementation)\b',
            r'\b(?:backend|frontend|fullstack|microservice)\b',
            r'\b(?:optimize|scalable|distributed|concurrent)\b'
        ]
        
        technical_terms = []
        for pattern in technical_patterns:
            matches = re.findall(pattern, sentence, re.IGNORECASE)
            technical_terms.extend(matches)
        
        return technical_terms
    
    def _calculate_formality_score(self, sentence: str) -> float:
        """Calculate formality score of sentence"""
        informal_indicators = [
            r'\b(?:gonna|wanna|gotta|kinda|sorta)\b',
            r'\b(?:yeah|yep|nope|ok|okay)\b',
            r'\b(?:stuff|thing|like|um|uh)\b'
        ]
        
        formal_indicators = [
            r'\b(?:therefore|however|furthermore|consequently)\b',
            r'\b(?:implement|utilize|demonstrate|accomplish)\b',
            r'\b(?:significant|substantial|comprehensive)\b'
        ]
        
        informal_count = sum(
            len(re.findall(pattern, sentence, re.IGNORECASE))
            for pattern in informal_indicators
        )
        
        formal_count = sum(
            len(re.findall(pattern, sentence, re.IGNORECASE))
            for pattern in formal_indicators
        )
        
        # Calculate score (-1 to 1, where -1 is very informal, 1 is very formal)
        total = informal_count + formal_count
        if total == 0:
            return 0
        
        return (formal_count - informal_count) / total
    
    def _detect_copy_paste_patterns(
        self, 
        sentence_analysis: List[Dict]
    ) -> bool:
        """Detect potential copy-paste patterns"""
        if len(sentence_analysis) < 3:
            return False
        
        # Look for sudden changes in complexity and formality
        complexity_changes = []
        formality_changes = []
        
        for i in range(1, len(sentence_analysis)):
            prev = sentence_analysis[i-1]
            curr = sentence_analysis[i]
            
            complexity_change = abs(curr["complexity"] - prev["complexity"])
            formality_change = abs(curr["formality"] - prev["formality"])
            
            complexity_changes.append(complexity_change)
            formality_changes.append(formality_change)
        
        # High variance suggests copy-paste
        complexity_variance = np.var(complexity_changes)
        formality_variance = np.var(formality_changes)
        
        return complexity_variance > 10 or formality_variance > 0.5
    
    def _detect_scripted_responses(
        self, 
        sentence_analysis: List[Dict]
    ) -> List[int]:
        """Detect potentially scripted responses"""
        scripted_indices = []
        
        for i, analysis in enumerate(sentence_analysis):
            # Scripted responses tend to be:
            # - Longer than average
            # - More formal
            # - Have consistent complexity
            if (analysis["length"] > 20 and 
                analysis["formality"] > 0.5 and
                analysis["complexity"] > 15):
                scripted_indices.append(i)
        
        return scripted_indices
    
    def _detect_vocabulary_changes(
        self, 
        sentence_analysis: List[Dict]
    ) -> bool:
        """Detect sudden vocabulary level changes"""
        if len(sentence_analysis) < 5:
            return False
        
        # Track technical term density
        tech_densities = []
        for analysis in sentence_analysis:
            word_count = analysis["length"]
            tech_count = len(analysis["technical_terms"])
            density = tech_count / word_count if word_count > 0 else 0
            tech_densities.append(density)
        
        # Look for sudden spikes
        for i in range(1, len(tech_densities)-1):
            prev_avg = np.mean(tech_densities[max(0, i-3):i])
            curr = tech_densities[i]
            
            if curr > prev_avg * 3 and curr > 0.2:  # Sudden 3x increase
                return True
        
        return False
    
    def _process_eye_tracking_data(
        self, 
        eye_data: List[Dict]
    ) -> Dict[str, Any]:
        """Process collected eye tracking data"""
        if not eye_data:
            return {
                "off_screen_glances": 0,
                "average_eye_contact_duration": 0,
                "frequent_direction_changes": False
            }
        
        # Count off-screen glances
        off_screen_count = sum(1 for data in eye_data if data["off_screen"])
        
        # Calculate average eye contact duration
        eye_contact_periods = []
        current_period = 0
        
        for data in eye_data:
            if data["eye_contact"]:
                current_period += 0.1  # Frame interval
            else:
                if current_period > 0:
                    eye_contact_periods.append(current_period)
                    current_period = 0
        
        avg_eye_contact = (
            np.mean(eye_contact_periods) if eye_contact_periods else 0
        )
        
        # Detect frequent direction changes
        direction_changes = 0
        for i in range(1, len(eye_data)):
            prev_h = eye_data[i-1]["gaze_direction"]["horizontal"]
            curr_h = eye_data[i]["gaze_direction"]["horizontal"]
            if abs(curr_h - prev_h) > 0.2:
                direction_changes += 1
        
        frequent_changes = direction_changes > len(eye_data) * 0.3
        
        return {
            "off_screen_glances": off_screen_count,
            "average_eye_contact_duration": avg_eye_contact,
            "frequent_direction_changes": frequent_changes
        }
    
    def _process_visual_indicators(
        self, 
        eye_data: List[Dict],
        gesture_data: List[Dict]
    ) -> Dict[str, Any]:
        """Process visual behavior indicators"""
        # Note: Some indicators require more sophisticated analysis
        # This is a simplified implementation
        
        indicators = {
            "screen_sharing_detected": False,  # Requires screen recording
            "multiple_monitors_suspected": False,
            "reading_gestures": 0,
            "note_taking_visible": False,
            "phone_usage_detected": False
        }
        
        # Detect reading gestures (systematic eye movement)
        if eye_data:
            reading_patterns = 0
            for i in range(1, len(eye_data)-1):
                # Check for left-to-right eye movement pattern
                if (eye_data[i-1]["gaze_direction"]["horizontal"] < -0.2 and
                    eye_data[i]["gaze_direction"]["horizontal"] > 0.2):
                    reading_patterns += 1
            
            indicators["reading_gestures"] = reading_patterns
        
        # Detect potential multiple monitors (frequent far-left/right glances)
        if eye_data:
            extreme_glances = sum(
                1 for data in eye_data
                if abs(data["gaze_direction"]["horizontal"]) > 0.5
            )
            indicators["multiple_monitors_suspected"] = extreme_glances > 10
        
        # Note-taking detection (hands below frame for extended periods)
        if gesture_data:
            hands_below_count = sum(
                1 for data in gesture_data
                if data["hands_visible"] > 0 and
                any(g["position"]["y"] > 0.8 for g in data["gestures"])
            )
            indicators["note_taking_visible"] = hands_below_count > 20
        
        return indicators
    
    def _process_environment_data(
        self, 
        env_data: List[Dict]
    ) -> Dict[str, Any]:
        """Process environment analysis data"""
        if not env_data:
            return {
                "background_changes": 0,
                "lighting_changes": 0,
                "camera_position_stable": True,
                "professional_setup": True
            }
        
        # Detect background changes (significant edge density changes)
        edge_densities = [data["edge_density"] for data in env_data]
        background_changes = 0
        
        for i in range(1, len(edge_densities)):
            if abs(edge_densities[i] - edge_densities[i-1]) > 0.1:
                background_changes += 1
        
        # Detect lighting changes
        brightness_values = [data["brightness"] for data in env_data]
        lighting_changes = 0
        
        for i in range(1, len(brightness_values)):
            if abs(brightness_values[i] - brightness_values[i-1]) > 20:
                lighting_changes += 1
        
        # Camera stability (would need more sophisticated tracking)
        camera_stable = background_changes < 3
        
        # Professional setup assessment
        avg_brightness = np.mean(brightness_values)
        brightness_variance = np.var(brightness_values)
        professional = (
            80 < avg_brightness < 200 and 
            brightness_variance < 100 and
            lighting_changes < 2
        )
        
        return {
            "background_changes": background_changes,
            "lighting_changes": lighting_changes,
            "camera_position_stable": camera_stable,
            "professional_setup": professional
        }
    
    def _calculate_response_patterns(
        self,
        video_results: Dict,
        audio_results: Dict,
        content_analysis: Dict
    ) -> Dict[str, Any]:
        """Calculate response timing patterns"""
        # This requires transcript with timestamps
        # Simplified implementation
        
        patterns = {
            "average_pause_before_technical": 5.0,  # Default
            "average_pause_before_behavioral": 3.0,  # Default
            "unusually_long_pauses": []
        }
        
        # Detect long pauses from silence periods
        if "voice_activity" in audio_results:
            silence_periods = audio_results.get("anomalies", {}).get(
                "silence_periods", []
            )
            
            # Filter for pauses longer than 5 seconds
            long_pauses = [
                {
                    "timestamp": period[0],
                    "duration": period[1] - period[0],
                    "question_type": "unknown"  # Would need transcript analysis
                }
                for period in silence_periods
                if period[1] - period[0] > 5
            ]
            
            patterns["unusually_long_pauses"] = long_pauses
        
        return patterns
    
    def _calculate_flow_metrics(
        self,
        video_results: Dict,
        audio_results: Dict
    ) -> Dict[str, Any]:
        """Calculate interview flow metrics"""
        return {
            "interruptions_by_candidate": 0,  # Requires speaker diarization
            "interruptions_by_interviewer": 0,  # Requires speaker diarization
            "connection_issues": 0,  # Would need quality tracking over time
            "total_silence_periods": len(
                audio_results.get("anomalies", {}).get("silence_periods", [])
            )
        }
    
    def _calculate_confidence_metrics(
        self,
        video_results: Dict,
        audio_results: Dict
    ) -> Dict[str, Any]:
        """Calculate confidence-related metrics"""
        # Process posture data
        posture_changes = 0
        if video_results.get("posture_data"):
            posture_data = video_results["posture_data"]
            for i in range(1, len(posture_data)):
                if posture_data[i]["slouching"] != posture_data[i-1]["slouching"]:
                    posture_changes += 1
        
        # Process gesture data for fidgeting
        fidgeting_instances = 0
        if video_results.get("gesture_data"):
            fidgeting_instances = sum(
                1 for data in video_results["gesture_data"]
                if any(g.get("fidgeting", False) for g in data["gestures"])
            )
        
        # Voice analysis would require pitch tracking
        # Simplified implementation
        voice_consistency = "stable"  # Default
        
        # Speech pace would require word timing analysis
        speech_pace_changes = 0  # Default
        
        # Filler words would require transcript analysis
        filler_frequency = "moderate"  # Default
        
        return {
            "posture_changes": posture_changes,
            "fidgeting_instances": fidgeting_instances,
            "voice_volume_consistency": voice_consistency,
            "speech_pace_changes": speech_pace_changes,
            "filler_words_frequency": filler_frequency
        }


# Utility function for easy usage
async def analyze_interview_video(
    video_path: str,
    transcript: Optional[str] = None
) -> Dict[str, Any]:
    """
    Main entry point for video analysis
    Returns complete metadata dictionary
    """
    analyzer = VideoAnalysisService()
    
    try:
        metadata = await analyzer.analyze_video_comprehensive(
            video_path, transcript
        )
        return asdict(metadata)
    except Exception as e:
        logger.error(f"Video analysis failed: {e}")
        raise


# Function to analyze video from URL (e.g., S3)
async def analyze_video_from_url(
    video_url: str,
    transcript: Optional[str] = None
) -> Dict[str, Any]:
    """
    Download and analyze video from URL
    """
    import tempfile
    import urllib.request
    
    # Download video to temporary file
    with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as tmp_file:
        urllib.request.urlretrieve(video_url, tmp_file.name)
        
        # Analyze the video
        metadata = await analyze_interview_video(tmp_file.name, transcript)
        
        # Clean up
        import os
        os.unlink(tmp_file.name)
        
        return metadata