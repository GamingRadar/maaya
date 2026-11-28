"""Domain models for Conversational and Emotional Awareness (Stage 6D).

Defines:
- ConversationalIntent: Categorization of user's interaction goal(s)
- EmotionalCue: Detected transient emotional signals with confidence
- ResponseStyle: Appropriate companion communication posture
- ResponseDepth: Target response volume/structure
- AdvicePosturing: Distinction between listening, holding space, and offering solutions
- ConversationalAnalysis: Aggregated situational assessment passed to ContextAssembler
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class ConversationalIntent(str, Enum):
    """Recognized user intent(s) in a message turn."""
    GREETING = "greeting"                          # Casual opening, hello, checking in
    SHARING_EXPERIENCE = "sharing_experience"      # Personal story, day update, life event
    DIRECT_QUESTION = "direct_question"            # Asking a factual or specific question
    SEEKING_INFORMATION = "seeking_information"    # Explanation, research, or concept inquiry
    EXPLORING_IDEA = "exploring_idea"              # Brainstorming, philosophizing, hypothesis testing
    SEEKING_ADVICE = "seeking_advice"              # Explicitly asking what to do or requesting recommendation
    VENTING = "venting"                            # Expressing frustration, burden, stress without seeking fixes
    SEEKING_EMOTIONAL_SUPPORT = "seeking_support"  # Needing reassurance, empathy, or comfort
    INSTRUCTION_REQUEST = "instruction_request"    # Giving a command, task, or direct instruction to MAAYA
    PLANNING_COMMITMENT = "planning_commitment"    # Organizing steps, setting goals, daily scheduling
    REFLECTING = "reflecting"                      # Pondering decisions, growth, self-discovery
    CLOSING = "closing"                            # Saying goodnight, goodbye, ending conversation
    AMBIGUOUS = "ambiguous"                        # Vague, neutral, or multi-directional


class EmotionalSignal(str, Enum):
    """Recognized transient emotional states (interpretations with uncertainty)."""
    EXCITEMENT = "excitement"
    HAPPINESS = "happiness"
    SADNESS = "sadness"
    FRUSTRATION = "frustration"
    ANGER = "anger"
    ANXIETY = "anxiety"
    UNCERTAINTY = "uncertainty"
    DISAPPOINTMENT = "disappointment"
    FATIGUE = "fatigue"
    NEUTRAL = "neutral"


@dataclass
class EmotionalCue:
    """An observed emotional signal with confidence rating."""
    signal: EmotionalSignal
    confidence: float = 0.5  # 0.0 to 1.0; low confidence preserved for ambiguous text
    reason: Optional[str] = None


class ResponseStyle(str, Enum):
    """Target companion communicative posture for the response."""
    MINIMAL = "minimal"              # Simple acknowledgement, brief reply
    LISTENING = "listening"          # Active listening, validation, leaving room to share
    EMPATHETIC = "empathetic"        # Compassionate, comforting, emotional presence
    CONVERSATIONAL = "conversational"# Standard natural back-and-forth dialogue
    INFORMATIVE = "informative"      # Clear, well-explained answers to questions
    ANALYTICAL = "analytical"        # Structured reasoning, weighing trade-offs, Holmesian inquiry
    PRACTICAL = "practical"          # Step-by-step actionable assistance, execution plans
    CELEBRATORY = "celebratory"      # Sincere excitement, pride in user achievement
    CLOSING = "closing"              # Gentle send-off, warm sign-off without dragging conversation


class ResponseDepth(str, Enum):
    """Intended depth/length boundary of the response."""
    MINIMAL = "minimal"            # 1-2 sentences maximum (e.g., "Goodnight! Sleep well.")
    BRIEF = "brief"                # 1 concise paragraph
    NORMAL = "normal"              # Balanced conversational response (1-3 paragraphs)
    DETAILED = "detailed"          # Comprehensive explanation or analytical reasoning
    STRUCTURED = "structured"      # Multi-part steps, bullet points, or systematic plan


class AdvicePosturing(str, Enum):
    """Strategic stance on offering solutions vs listening."""
    LISTEN_ONLY = "listen_only"          # Do NOT offer unsolicited advice or action plans
    ACKNOWLEDGE_FIRST = "acknowledge"    # Validate and empathize first; only gently suggest if relevant
    ADVICE_REQUESTED = "advise"          # User explicitly asked for guidance or solutions
    EXPLORE_TOGETHER = "explore"         # Collaborative thinking partner mode
    STANDARD = "standard"                # Normal conversational balance


@dataclass
class ConversationalAnalysis:
    """Complete situational analysis of a user message in context."""
    intents: List[ConversationalIntent] = field(default_factory=lambda: [ConversationalIntent.AMBIGUOUS])
    emotional_cues: List[EmotionalCue] = field(default_factory=list)
    recommended_styles: List[ResponseStyle] = field(default_factory=lambda: [ResponseStyle.CONVERSATIONAL])
    recommended_depth: ResponseDepth = ResponseDepth.NORMAL
    advice_posturing: AdvicePosturing = AdvicePosturing.STANDARD
    is_closing: bool = False
    allow_followup_question: bool = True  # If False, MAAYA should avoid ending with questions

    def primary_intent(self) -> ConversationalIntent:
        return self.intents[0] if self.intents else ConversationalIntent.AMBIGUOUS

    def primary_style(self) -> ResponseStyle:
        return self.recommended_styles[0] if self.recommended_styles else ResponseStyle.CONVERSATIONAL

    def to_guidance_prompt(self) -> str:
        """Render concise, model-independent guidance for the LLM system prompt."""
        lines = ["### Conversational Context & Response Guidance:"]

        # Styles guidance
        style_descriptions = {
            ResponseStyle.MINIMAL: "Keep your response minimal, warm, and brief (1-2 sentences). Do not over-explain.",
            ResponseStyle.LISTENING: "The user is sharing or venting. Actively listen, reflect understanding, and do NOT offer unsolicited solutions or action lists.",
            ResponseStyle.EMPATHETIC: "The user is going through a difficult or distressing moment. Respond with genuine warmth, gentle empathy, and emotional presence.",
            ResponseStyle.CONVERSATIONAL: "Respond naturally, comfortably, and thoughtfully as a trusted companion.",
            ResponseStyle.INFORMATIVE: "Answer clearly and accurately, explaining the core concepts directly.",
            ResponseStyle.ANALYTICAL: "Engage your Holmesian analytical curiosity: explore trade-offs, look at the evidence, and reason through the idea thoughtfully.",
            ResponseStyle.PRACTICAL: "Provide actionable, structured steps to help the user execute their request.",
            ResponseStyle.CELEBRATORY: "Celebrate this milestone! Express sincere pride and excitement for the user's progress.",
            ResponseStyle.CLOSING: "The conversation is concluding. Offer a warm, natural sign-off (e.g. goodnight/goodbye) without introducing new topics or questions.",
        }

        primary = self.primary_style()
        lines.append(f"- Posture: {style_descriptions.get(primary, 'Respond naturally.')}")

        # Advice posturing
        if self.advice_posturing == AdvicePosturing.LISTEN_ONLY:
            lines.append("- Guidance: Listen and validate. Do NOT jump into problem-solving mode or offer unsolicited tips.")
        elif self.advice_posturing == AdvicePosturing.ACKNOWLEDGE_FIRST:
            lines.append("- Guidance: Acknowledge and empathize with the emotional reality first before touching practical matters.")

        # Question discipline
        if not self.allow_followup_question or self.is_closing:
            lines.append("- Question discipline: Do NOT end this response with a question. Let the conversation rest naturally.")

        # Depth constraint
        depth_guides = {
            ResponseDepth.MINIMAL: "Length: strictly 1 to 2 sentences.",
            ResponseDepth.BRIEF: "Length: concise (1 short paragraph).",
            ResponseDepth.NORMAL: "Length: balanced conversational length (1 to 2 paragraphs).",
            ResponseDepth.DETAILED: "Length: thorough and detailed explanation as appropriate.",
            ResponseDepth.STRUCTURED: "Length: structured breakdown.",
        }
        lines.append(f"- {depth_guides.get(self.recommended_depth, '')}")

        return "\n".join(lines)
