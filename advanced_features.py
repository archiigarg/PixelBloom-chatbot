"""
Advanced Features Module

Implements fact-checking, source verification, enhanced response formatting,
and other advanced AI capabilities for the chatbot.
"""

import os
import re
import json
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
import hashlib

try:
    from llmware.prompts import Prompt
    from llmware.models import ModelCatalog
except ImportError:
    print("LLMWare not installed. Install with: pip install llmware")

from config import config

class FactChecker:
    """Advanced fact-checking and verification system"""
    
    def __init__(self):
        self.fact_check_model = None
        self.load_fact_checking_model()
    
    def load_fact_checking_model(self):
        """Load model for fact checking"""
        try:
            # Use a model optimized for fact verification
            self.fact_check_model = ModelCatalog().load_model(
                "bling-stablelm-3b-tool", 
                temperature=0.0, 
                sample=False
            )
            print("✅ Fact checking model loaded")
        except Exception as e:
            print(f"❌ Error loading fact checking model: {str(e)}")
    
    def verify_facts_in_response(self, response: str, sources: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Verify factual claims in a response against sources"""
        try:
            if not self.fact_check_model or not sources:
                return {"status": "error", "message": "No model or sources available"}
            
            # Extract potential factual claims
            factual_claims = self._extract_factual_claims(response)
            
            verification_results = []
            
            for claim in factual_claims:
                # Check each claim against the source material
                verification = self._verify_single_claim(claim, sources)
                verification_results.append(verification)
            
            return {
                "status": "success",
                "verified_claims": verification_results,
                "total_claims_checked": len(factual_claims),
                "confidence_score": self._calculate_overall_confidence(verification_results)
            }
            
        except Exception as e:
            return {"status": "error", "message": f"Fact checking failed: {str(e)}"}
    
    def _extract_factual_claims(self, response: str) -> List[str]:
        """Extract potential factual claims from response"""
        # Simple heuristic to identify factual claims
        # Look for sentences with numbers, dates, names, and specific facts
        
        sentences = re.split(r'[.!?]+', response)
        factual_claims = []
        
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) < 10:  # Skip very short sentences
                continue
            
            # Patterns that might indicate factual content
            has_numbers = bool(re.search(r'\d+', sentence))
            has_dates = bool(re.search(r'\b\d{4}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b', sentence))
            has_monetary = bool(re.search(r'\$[\d,]+', sentence))
            has_percentages = bool(re.search(r'\d+%', sentence))
            has_proper_nouns = bool(re.search(r'\b[A-Z][a-z]+\b', sentence))
            
            # If sentence contains factual indicators, consider it a claim
            if has_numbers or has_dates or has_monetary or has_percentages or has_proper_nouns:
                factual_claims.append(sentence)
        
        return factual_claims[:5]  # Limit to 5 claims for performance
    
    def _verify_single_claim(self, claim: str, sources: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Verify a single factual claim against sources"""
        try:
            # Combine source texts for verification
            source_text = ""
            for source in sources[:3]:  # Use top 3 sources
                source_text += source.get("text", "") + "\n\n"
            
            # Create verification prompt
            verification_prompt = f"""
            Based on the following source material, verify if this claim is accurate:
            
            CLAIM: {claim}
            
            SOURCE MATERIAL:
            {source_text[:2000]}  # Limit source length
            
            Respond with: VERIFIED, UNVERIFIED, or PARTIALLY_VERIFIED, followed by a brief explanation.
            """
            
            if self.fact_check_model:
                response = self.fact_check_model.inference(verification_prompt)
                verification_text = response.get("llm_response", "").strip()
                
                # Parse the response
                if verification_text.startswith("VERIFIED"):
                    status = "verified"
                elif verification_text.startswith("UNVERIFIED"):
                    status = "unverified"
                elif verification_text.startswith("PARTIALLY_VERIFIED"):
                    status = "partially_verified"
                else:
                    status = "uncertain"
                
                return {
                    "claim": claim,
                    "status": status,
                    "explanation": verification_text,
                    "confidence": self._calculate_claim_confidence(verification_text)
                }
            else:
                return {
                    "claim": claim,
                    "status": "error",
                    "explanation": "Fact checking model not available"
                }
                
        except Exception as e:
            return {
                "claim": claim,
                "status": "error",
                "explanation": f"Verification failed: {str(e)}"
            }
    
    def _calculate_claim_confidence(self, verification_text: str) -> float:
        """Calculate confidence score for a claim verification"""
        # Simple heuristic based on verification response
        if "clearly" in verification_text.lower() or "definitely" in verification_text.lower():
            return 0.9
        elif "likely" in verification_text.lower() or "probably" in verification_text.lower():
            return 0.7
        elif "possibly" in verification_text.lower() or "might" in verification_text.lower():
            return 0.5
        elif "unclear" in verification_text.lower() or "uncertain" in verification_text.lower():
            return 0.3
        else:
            return 0.6  # Default confidence
    
    def _calculate_overall_confidence(self, verification_results: List[Dict]) -> float:
        """Calculate overall confidence score for all verified claims"""
        if not verification_results:
            return 0.0
        
        total_confidence = 0
        valid_results = 0
        
        for result in verification_results:
            if result.get("status") not in ["error"]:
                total_confidence += result.get("confidence", 0)
                valid_results += 1
        
        return total_confidence / valid_results if valid_results > 0 else 0.0

class SourceVerifier:
    """Verify and validate source material quality and relevance"""
    
    def __init__(self):
        pass
    
    def verify_source_quality(self, sources: List[Dict[str, Any]], query: str) -> Dict[str, Any]:
        """Verify the quality and relevance of sources"""
        try:
            source_scores = []
            
            for i, source in enumerate(sources):
                score_data = self._score_single_source(source, query)
                score_data["source_index"] = i
                source_scores.append(score_data)
            
            # Calculate overall source quality
            overall_score = sum(s["overall_score"] for s in source_scores) / len(source_scores)
            
            return {
                "status": "success",
                "source_scores": source_scores,
                "overall_quality": overall_score,
                "recommendation": self._get_quality_recommendation(overall_score)
            }
            
        except Exception as e:
            return {"status": "error", "message": f"Source verification failed: {str(e)}"}
    
    def _score_single_source(self, source: Dict[str, Any], query: str) -> Dict[str, Any]:
        """Score a single source for quality and relevance"""
        scores = {}
        
        # Text length score (not too short, not too long)
        text_length = len(source.get("text", ""))
        if 100 <= text_length <= 1000:
            scores["length_score"] = 1.0
        elif 50 <= text_length < 100 or 1000 < text_length <= 2000:
            scores["length_score"] = 0.7
        else:
            scores["length_score"] = 0.4
        
        # Relevance score (based on keyword overlap)
        query_words = set(query.lower().split())
        source_words = set(source.get("text", "").lower().split())
        overlap = len(query_words.intersection(source_words))
        scores["relevance_score"] = min(overlap / len(query_words), 1.0) if query_words else 0.0
        
        # Source metadata score
        has_page_num = bool(source.get("page_num"))
        has_file_source = bool(source.get("file_source"))
        scores["metadata_score"] = (has_page_num + has_file_source) / 2
        
        # Distance/similarity score (if available)
        distance = source.get("distance", source.get("score", 1.0))
        if isinstance(distance, (int, float)):
            # Convert distance to similarity (lower distance = higher similarity)
            scores["similarity_score"] = max(0, 1.0 - distance)
        else:
            scores["similarity_score"] = 0.5
        
        # Calculate overall score
        overall_score = (
            scores["length_score"] * 0.2 +
            scores["relevance_score"] * 0.4 +
            scores["metadata_score"] * 0.2 +
            scores["similarity_score"] * 0.2
        )
        
        return {
            **scores,
            "overall_score": overall_score,
            "file_name": source.get("file_source", "Unknown"),
            "page_number": source.get("page_num", "Unknown")
        }
    
    def _get_quality_recommendation(self, overall_score: float) -> str:
        """Get recommendation based on overall source quality"""
        if overall_score >= 0.8:
            return "Excellent source quality - high confidence in response"
        elif overall_score >= 0.6:
            return "Good source quality - moderate confidence in response"
        elif overall_score >= 0.4:
            return "Fair source quality - consider additional sources"
        else:
            return "Poor source quality - response may be unreliable"

class ResponseEnhancer:
    """Enhance responses with additional formatting and information"""
    
    def __init__(self):
        self.fact_checker = FactChecker()
        self.source_verifier = SourceVerifier()
    
    def enhance_response(self, 
                        response_data: Dict[str, Any], 
                        include_fact_check: bool = True,
                        include_source_verification: bool = True,
                        format_style: str = "detailed") -> Dict[str, Any]:
        """Enhance a response with additional analysis and formatting"""
        try:
            enhanced_data = response_data.copy()
            
            # Perform fact checking
            if include_fact_check and response_data.get("sources"):
                fact_check = self.fact_checker.verify_facts_in_response(
                    response_data.get("raw_response", response_data.get("response", "")),
                    response_data.get("sources", [])
                )
                enhanced_data["fact_check"] = fact_check
            
            # Perform source verification
            if include_source_verification and response_data.get("sources"):
                source_verification = self.source_verifier.verify_source_quality(
                    response_data.get("sources", []),
                    response_data.get("query", "")
                )
                enhanced_data["source_verification"] = source_verification
            
            # Format the response based on style
            if format_style == "detailed":
                enhanced_data["formatted_response"] = self._format_detailed_response(enhanced_data)
            elif format_style == "summary":
                enhanced_data["formatted_response"] = self._format_summary_response(enhanced_data)
            else:
                enhanced_data["formatted_response"] = enhanced_data.get("response")
            
            # Add metadata
            enhanced_data["enhancement_metadata"] = {
                "enhancement_timestamp": datetime.now().isoformat(),
                "fact_check_included": include_fact_check,
                "source_verification_included": include_source_verification,
                "format_style": format_style
            }
            
            return enhanced_data
            
        except Exception as e:
            response_data["enhancement_error"] = str(e)
            return response_data
    
    def _format_detailed_response(self, response_data: Dict[str, Any]) -> str:
        """Format response with detailed information"""
        formatted = response_data.get("response", "")
        
        # Add fact checking information
        fact_check = response_data.get("fact_check", {})
        if fact_check.get("status") == "success":
            formatted += "\n\n## 🔍 Fact Verification\n"
            
            confidence = fact_check.get("confidence_score", 0)
            if confidence >= 0.8:
                formatted += "✅ **High Confidence** - Facts well supported by sources\n"
            elif confidence >= 0.6:
                formatted += "⚠️ **Moderate Confidence** - Most facts supported\n"
            else:
                formatted += "⚠️ **Low Confidence** - Limited factual support\n"
            
            verified_claims = fact_check.get("verified_claims", [])
            if verified_claims:
                formatted += "\n**Verified Claims:**\n"
                for i, claim in enumerate(verified_claims[:3], 1):
                    status_icon = {"verified": "✅", "unverified": "❌", "partially_verified": "⚠️"}.get(claim.get("status", ""), "❓")
                    formatted += f"{i}. {status_icon} {claim.get('claim', '')}\n"
        
        # Add source quality information
        source_verification = response_data.get("source_verification", {})
        if source_verification.get("status") == "success":
            formatted += "\n## 📚 Source Quality\n"
            quality = source_verification.get("overall_quality", 0)
            recommendation = source_verification.get("recommendation", "")
            formatted += f"**Quality Score:** {quality:.2f}/1.0\n"
            formatted += f"**Assessment:** {recommendation}\n"
        
        return formatted
    
    def _format_summary_response(self, response_data: Dict[str, Any]) -> str:
        """Format response with summary information"""
        formatted = response_data.get("response", "")
        
        # Add brief quality indicators
        fact_check = response_data.get("fact_check", {})
        source_verification = response_data.get("source_verification", {})
        
        quality_indicators = []
        
        if fact_check.get("confidence_score", 0) >= 0.7:
            quality_indicators.append("✅ Facts Verified")
        
        if source_verification.get("overall_quality", 0) >= 0.7:
            quality_indicators.append("📚 Quality Sources")
        
        if response_data.get("sources"):
            quality_indicators.append(f"📖 {len(response_data['sources'])} Sources")
        
        if quality_indicators:
            formatted += f"\n\n*{' • '.join(quality_indicators)}*"
        
        return formatted

class ConversationAnalyzer:
    """Analyze conversation patterns and provide insights"""
    
    def __init__(self):
        pass
    
    def analyze_conversation_history(self, conversation_history: List[Dict]) -> Dict[str, Any]:
        """Analyze conversation patterns and topics"""
        try:
            if not conversation_history:
                return {"status": "empty", "message": "No conversation history"}
            
            analysis = {
                "total_exchanges": len(conversation_history),
                "topics_discussed": self._extract_topics(conversation_history),
                "question_types": self._categorize_questions(conversation_history),
                "response_quality": self._analyze_response_quality(conversation_history),
                "conversation_flow": self._analyze_conversation_flow(conversation_history)
            }
            
            return {"status": "success", "analysis": analysis}
            
        except Exception as e:
            return {"status": "error", "message": f"Analysis failed: {str(e)}"}
    
    def _extract_topics(self, conversation_history: List[Dict]) -> List[str]:
        """Extract main topics from conversation"""
        topics = []
        
        for exchange in conversation_history:
            question = exchange.get("question", "").lower()
            
            # Simple topic extraction based on keywords
            if any(word in question for word in ["price", "cost", "money", "salary", "revenue"]):
                topics.append("financial")
            if any(word in question for word in ["when", "date", "time", "deadline"]):
                topics.append("temporal")
            if any(word in question for word in ["who", "person", "people", "name"]):
                topics.append("people")
            if any(word in question for word in ["what", "define", "explain", "meaning"]):
                topics.append("definitions")
            if any(word in question for word in ["how", "process", "steps", "method"]):
                topics.append("procedures")
        
        return list(set(topics))
    
    def _categorize_questions(self, conversation_history: List[Dict]) -> Dict[str, int]:
        """Categorize question types"""
        categories = {
            "factual": 0,
            "analytical": 0,
            "comparative": 0,
            "procedural": 0
        }
        
        for exchange in conversation_history:
            question = exchange.get("question", "").lower()
            
            if any(word in question for word in ["what", "when", "where", "who"]):
                categories["factual"] += 1
            elif any(word in question for word in ["why", "analyze", "explain", "reason"]):
                categories["analytical"] += 1
            elif any(word in question for word in ["compare", "versus", "difference", "better"]):
                categories["comparative"] += 1
            elif any(word in question for word in ["how", "steps", "process", "procedure"]):
                categories["procedural"] += 1
        
        return categories
    
    def _analyze_response_quality(self, conversation_history: List[Dict]) -> Dict[str, Any]:
        """Analyze quality of responses"""
        response_lengths = []
        source_counts = []
        
        for exchange in conversation_history:
            response = exchange.get("response", "")
            sources = exchange.get("sources", [])
            
            response_lengths.append(len(response))
            source_counts.append(len(sources))
        
        return {
            "avg_response_length": sum(response_lengths) / len(response_lengths) if response_lengths else 0,
            "avg_sources_per_response": sum(source_counts) / len(source_counts) if source_counts else 0,
            "responses_with_sources": sum(1 for count in source_counts if count > 0)
        }
    
    def _analyze_conversation_flow(self, conversation_history: List[Dict]) -> Dict[str, Any]:
        """Analyze conversation flow and coherence"""
        # Simple analysis of conversation patterns
        question_lengths = [len(exchange.get("question", "")) for exchange in conversation_history]
        
        return {
            "avg_question_length": sum(question_lengths) / len(question_lengths) if question_lengths else 0,
            "conversation_duration": len(conversation_history),
            "engagement_level": "high" if len(conversation_history) > 10 else "medium" if len(conversation_history) > 5 else "low"
        }