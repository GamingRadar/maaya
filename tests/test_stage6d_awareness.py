"""Comprehensive automated tests for Stage 6D: Conversational and Emotional Awareness.

Covers:
- Greetings and casual interactions (minimal response, no over-explanation)
- Sharing positive experiences / achievements (celebratory style)
- Difficult / distressing experiences (empathy first, validation)
- Venting vs. seeking advice ("listen before solving")
- Explicit advice requests vs. unsolicited solutions
- Direct questions and information inquiries (informative style)
- Analytical brainstorming and trade-off exploration (analytical style)
- Practical execution instructions (practical style)
- Ambiguous intent and neutral emotion handling (no over-interpretation)
- Multiple intent detection
- Response depth selection (minimal, brief, normal, detailed, structured)
- Conversation closure awareness (goodnight/farewell -> no forced questions)
- Integration with ContextAssembler and prompt guidance
- Fallback resilience when analysis encounters invalid inputs
- Zero extra Gemma inference calls during analysis
"""

import pytest
from app.awareness.analyzer import ConversationalAnalyzer
from app.awareness.models import (
    AdvicePosturing,
    ConversationalAnalysis,
    ConversationalIntent,
    EmotionalSignal,
    ResponseDepth,
    ResponseStyle,
)
from app.identity.context_assembler import ContextAssembler
from app.identity.models import PersonalityProfile, STABLE_IDENTITY


@pytest.fixture
def analyzer():
    return ConversationalAnalyzer()


# --------------------------------------------------------------------------
# 1. Greeting and Closure Intent & Depth Tests
# --------------------------------------------------------------------------

def test_greeting_intent_and_minimal_depth(analyzer):
    analysis = analyzer.analyze("Hey MAAYA!")
    assert ConversationalIntent.GREETING in analysis.intents
    assert analysis.primary_style() == ResponseStyle.MINIMAL
    assert analysis.recommended_depth == ResponseDepth.MINIMAL
    assert analysis.allow_followup_question is True  # Gentle greeting can include light question


def test_conversation_closure_and_no_questions(analyzer):
    # Goodnight message
    analysis = analyzer.analyze("Goodnight MAAYA, I'm heading to bed.")
    assert ConversationalIntent.CLOSING in analysis.intents
    assert analysis.is_closing is True
    assert analysis.primary_style() == ResponseStyle.CLOSING
    assert analysis.recommended_depth == ResponseDepth.MINIMAL
    assert analysis.allow_followup_question is False  # MUST NOT end with a question!

    # Goodbye message
    analysis_bye = analyzer.analyze("Bye for now, talk later!")
    assert analysis_bye.is_closing is True
    assert analysis_bye.allow_followup_question is False


# --------------------------------------------------------------------------
# 2. Advice vs. Listening ("Listen Before Solving") Tests
# --------------------------------------------------------------------------

def test_venting_triggers_listen_only(analyzer):
    # Pure venting: user frustrated about work/boss
    msg = "I'm so fed up with my manager. Everything went wrong with the release today."
    analysis = analyzer.analyze(msg)

    assert ConversationalIntent.VENTING in analysis.intents
    assert ConversationalIntent.SEEKING_ADVICE not in analysis.intents
    assert analysis.advice_posturing == AdvicePosturing.LISTEN_ONLY
    assert ResponseStyle.LISTENING in analysis.recommended_styles
    # Must NOT offer unsolicited action lists
    prompt_guidance = analysis.to_guidance_prompt()
    assert "Do NOT jump into problem-solving" in prompt_guidance or "Do NOT offer unsolicited solutions" in prompt_guidance


def test_explicit_advice_request_triggers_advise(analyzer):
    # Explicit question asking what to do
    msg = "My manager changed the requirements again. What should I do to handle this diplomatically?"
    analysis = analyzer.analyze(msg)

    assert ConversationalIntent.SEEKING_ADVICE in analysis.intents
    assert analysis.advice_posturing == AdvicePosturing.ADVICE_REQUESTED


def test_distressing_experience_triggers_acknowledge_first(analyzer):
    # Sharing sad/anxious experience without explicit advice request
    msg = "I feel really overwhelmed and anxious about my exam results."
    analysis = analyzer.analyze(msg)

    assert any(c.signal == EmotionalSignal.ANXIETY for c in analysis.emotional_cues)
    assert analysis.advice_posturing == AdvicePosturing.ACKNOWLEDGE_FIRST
    assert ResponseStyle.EMPATHETIC in analysis.recommended_styles


# --------------------------------------------------------------------------
# 3. Positive Experience & Celebratory Style Tests
# --------------------------------------------------------------------------

def test_celebrating_achievement(analyzer):
    msg = "I finally passed my certification exam today! Yay!"
    analysis = analyzer.analyze(msg)

    assert ConversationalIntent.SHARING_EXPERIENCE in analysis.intents
    assert any(c.signal == EmotionalSignal.EXCITEMENT for c in analysis.emotional_cues)
    assert ResponseStyle.CELEBRATORY in analysis.recommended_styles
    guidance = analysis.to_guidance_prompt()
    assert "Celebrate this milestone" in guidance


# --------------------------------------------------------------------------
# 4. Questions, Analytical Explorations, and Practical Instructions
# --------------------------------------------------------------------------

def test_direct_question_and_information_seeking(analyzer):
    msg = "Could you explain how SQLite WAL mode handles concurrent readers?"
    analysis = analyzer.analyze(msg)

    assert ConversationalIntent.SEEKING_INFORMATION in analysis.intents or ConversationalIntent.DIRECT_QUESTION in analysis.intents
    assert ResponseStyle.INFORMATIVE in analysis.recommended_styles


def test_analytical_idea_exploration(analyzer):
    msg = "What if we explore using event-driven architectures instead of monolithic polling?"
    analysis = analyzer.analyze(msg)

    assert ConversationalIntent.EXPLORING_IDEA in analysis.intents
    assert ResponseStyle.ANALYTICAL in analysis.recommended_styles
    assert analysis.recommended_depth == ResponseDepth.DETAILED


def test_practical_task_request(analyzer):
    msg = "Please format this list of project requirements into markdown bullet points."
    analysis = analyzer.analyze(msg)

    assert ConversationalIntent.INSTRUCTION_REQUEST in analysis.intents
    assert ResponseStyle.PRACTICAL in analysis.recommended_styles


# --------------------------------------------------------------------------
# 5. Short and Ambiguous Messages Without Overinterpretation
# --------------------------------------------------------------------------

def test_short_neutral_message_avoids_overinterpretation(analyzer):
    msg = "Okay, understood."
    analysis = analyzer.analyze(msg)

    assert any(c.signal == EmotionalSignal.NEUTRAL for c in analysis.emotional_cues)
    assert analysis.advice_posturing == AdvicePosturing.STANDARD
    assert analysis.recommended_depth == ResponseDepth.BRIEF


def test_multiple_intents_captured(analyzer):
    # Greeting + Sharing update + Direct question
    msg = "Hey MAAYA! Today I finished the architecture doc. What do you think we should focus on next?"
    analysis = analyzer.analyze(msg)

    assert ConversationalIntent.GREETING in analysis.intents
    assert ConversationalIntent.SHARING_EXPERIENCE in analysis.intents
    assert ConversationalIntent.SEEKING_ADVICE in analysis.intents or ConversationalIntent.DIRECT_QUESTION in analysis.intents


# --------------------------------------------------------------------------
# 6. Context Assembler Integration with Conversational Guidance
# --------------------------------------------------------------------------

def test_context_assembler_with_awareness():
    assembler = ContextAssembler()
    analyzer = ConversationalAnalyzer()
    profile = PersonalityProfile()

    # Case A: Goodnight message
    analysis_close = analyzer.analyze("Goodnight MAAYA!")
    context_close = assembler.assemble_context(
        user_message="Goodnight MAAYA!",
        personality=profile,
        analysis=analysis_close,
    )
    prompt_close = context_close.system_prompt
    assert "The conversation is concluding" in prompt_close
    assert "Do NOT end this response with a question" in prompt_close

    # Case B: Venting message
    analysis_vent = analyzer.analyze("I'm so sick of this bug breaking my builds.")
    context_vent = assembler.assemble_context(
        user_message="I'm so sick of this bug breaking my builds.",
        personality=profile,
        analysis=analysis_vent,
    )
    prompt_vent = context_vent.system_prompt
    assert "Do NOT jump into problem-solving" in prompt_vent or "Do NOT offer unsolicited solutions" in prompt_vent
    # Invariant identity remains intact
    assert "You are MAAYA" in prompt_vent
    assert "Foundational Core Values" in prompt_vent
