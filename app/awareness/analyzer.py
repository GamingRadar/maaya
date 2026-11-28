"""Lightweight, deterministic Conversational and Emotional Analyzer (Stage 6D).

Performs:
1. Intent detection (multi-intent capable, confidence-aware)
2. Emotional cue detection (interpretations with uncertainty)
3. Advice vs. listening distinction ("listen before solving")
4. Response style selection
5. Response depth and conversation closure awareness

Designed to run in sub-millisecond execution time on the Snapdragon 710 / Termux without
requiring expensive or redundant LLM inferences.
"""

import re
from typing import List, Optional, Tuple

from app.awareness.models import (
    AdvicePosturing,
    ConversationalAnalysis,
    ConversationalIntent,
    EmotionalCue,
    EmotionalSignal,
    ResponseDepth,
    ResponseStyle,
)


def _clean_text(text: str) -> str:
    """Normalize text for analysis."""
    return text.strip().lower()


class ConversationalAnalyzer:
    """Fast, deterministic conversational and emotional awareness analyzer."""

    def analyze(
        self,
        user_message: str,
        recent_history: Optional[List[dict]] = None,
    ) -> ConversationalAnalysis:
        """Analyze message intent, emotional signals, and determine response strategy."""
        text = _clean_text(user_message)

        # 1. Detect Intents
        intents = self._detect_intents(text)

        # 2. Detect Emotional Cues
        emotional_cues = self._detect_emotional_cues(text)

        # 3. Determine Advice vs. Listening posture
        advice_posturing = self._determine_advice_posture(text, intents, emotional_cues)

        # 4. Determine Closure
        is_closing = ConversationalIntent.CLOSING in intents

        # 5. Determine Recommended Response Styles
        recommended_styles = self._determine_response_styles(
            text, intents, emotional_cues, advice_posturing, is_closing
        )

        # 6. Determine Response Depth & Question Discipline
        depth, allow_question = self._determine_depth_and_question(
            text, intents, recommended_styles, is_closing
        )

        return ConversationalAnalysis(
            intents=intents,
            emotional_cues=emotional_cues,
            recommended_styles=recommended_styles,
            recommended_depth=depth,
            advice_posturing=advice_posturing,
            is_closing=is_closing,
            allow_followup_question=allow_question,
        )

    def _detect_intents(self, text: str) -> List[ConversationalIntent]:
        """Detect potential user intents."""
        intents: List[ConversationalIntent] = []

        # Closing signals (goodnight, bye, heading to bed)
        closing_patterns = [
            r"\b(good\s*night|night\s*maaya|sleep\s*well|sweet\s*dreams)\b",
            r"\b(bye|goodbye|see\s*you|talk\s*later|catch\s*you\s*later|have\s*a\s*good\s*(night|day|one))\b",
            r"(i'?m\s*(heading\s*to\s*bed|going\s*to\s*sleep|logging\s*off))",
        ]
        if any(re.search(p, text) for p in closing_patterns):
            intents.append(ConversationalIntent.CLOSING)

        # Greeting signals
        greeting_patterns = [
            r"^(hi|hello|hey|good\s*(morning|afternoon|evening)|howdy|greetings)\b",
            r"\b(hey\s*there|hi\s*maaya|hello\s*maaya|hey\s*maaya)\b",
            r"^(how\s*are\s*you|how'?s\s*it\s*going|what'?s\s*up)\b",
        ]
        if any(re.search(p, text) for p in greeting_patterns):
            intents.append(ConversationalIntent.GREETING)

        # Advice request signals (explicitly asking what to do)
        advice_patterns = [
            r"(what\s+should\s+i\s+do|any\s+advice|can\s+you\s+advise|what\s+do\s+you\s+recommend)",
            r"(how\s+would\s+you\s+handle|what\s+would\s+you\s+do|give\s+me\s+some\s+tips)",
            r"(how\s+can\s+i\s+(fix|solve|improve|deal\s+with))",
            r"(what\s+do\s+you\s+think\s+we\s+should\s+focus\s+on)",
        ]
        if any(re.search(p, text) for p in advice_patterns):
            intents.append(ConversationalIntent.SEEKING_ADVICE)

        # Venting signals (frustration/distress without asking for fixes)
        venting_patterns = [
            r"(i'?m\s+so\s+(tired|sick|fed\s+up|done|exhausted)\s+(of|with))",
            r"(everything\s+went\s+wrong|it\s+sucks|what\s+a\s+disaster)",
            r"(i\s+hate\s+when|it\s+is\s+so\s+frustrating|can'?t\s+believe\s+this)",
            r"(my\s+(boss|manager|colleague|code|day)\s+is\s+driving\s+me\s+crazy)",
        ]
        if any(re.search(p, text) for p in venting_patterns):
            intents.append(ConversationalIntent.VENTING)

        # Seeking emotional support
        support_patterns = [
            r"(i\s+feel\s+really\s+(down|lost|alone|sad|hopeless|depressed))",
            r"(i\s+feel\s+like\s+giving\s+up|i\s+just\s+need\s+a\s+hug|comfort\s+me)",
        ]
        if any(re.search(p, text) for p in support_patterns):
            intents.append(ConversationalIntent.SEEKING_EMOTIONAL_SUPPORT)

        # Sharing experience / personal update
        experience_patterns = [
            r"(today\s+i|yesterday\s+i|earlier\s+today|this\s+morning\s+i)",
            r"(i\s+(went|finished|completed|met|visited|bought|watched|read|passed|won|got))",
            r"(just\s+(got\s+back|came\s+home|finished|passed|achieved|deployed))",
            r"(finally\s+(passed|finished|got|completed|won))",
        ]
        if any(re.search(p, text) for p in experience_patterns):
            intents.append(ConversationalIntent.SHARING_EXPERIENCE)

        # Exploring idea / brainstorming (check before generic question)
        idea_patterns = [
            r"(what\s+if|i\s+wonder\s+if|i'?ve\s+been\s+thinking\s+about|an\s+idea\s+for)",
            r"(let'?s\s+(brainstorm|think\s+through|explore|consider))",
        ]
        if any(re.search(p, text) for p in idea_patterns):
            intents.append(ConversationalIntent.EXPLORING_IDEA)

        # Direct Question / Information seeking
        if text.endswith("?") or re.search(r"^(what|why|how|when|where|who|is\s+there|could\s+you\s+explain)\b", text):
            if ConversationalIntent.SEEKING_ADVICE not in intents and ConversationalIntent.EXPLORING_IDEA not in intents:
                if re.search(r"\b(explain|how\s+does|what\s+is|tell\s+me\s+about)\b", text):
                    intents.append(ConversationalIntent.SEEKING_INFORMATION)
                else:
                    intents.append(ConversationalIntent.DIRECT_QUESTION)

        # Planning / Commitment
        plan_patterns = [
            r"(let'?s\s+(plan|schedule|organize)|my\s+plan\s+is|i\s+need\s+to\s+plan)",
            r"(tomorrow\s+i\s+will|next\s+week\s+i\s+plan\s+to|step\s+1)",
        ]
        if any(re.search(p, text) for p in plan_patterns):
            intents.append(ConversationalIntent.PLANNING_COMMITMENT)

        # Practical instruction request
        inst_patterns = [
            r"^(please\s+)?(format|list|generate|write|summarize|translate|calculate|create)\b",
            r"(help\s+me\s+(write|build|code|draft))",
        ]
        if any(re.search(p, text) for p in inst_patterns):
            intents.append(ConversationalIntent.INSTRUCTION_REQUEST)

        # Default fallback if no specific intent caught
        if not intents:
            intents.append(ConversationalIntent.AMBIGUOUS)

        return intents

    def _detect_emotional_cues(self, text: str) -> List[EmotionalCue]:
        """Detect lightweight emotional signals with confidence ratings."""
        cues: List[EmotionalCue] = []

        # 1. Excitement / Joy / Pride
        if re.search(r"\b(yay|awesome|hurray|celebrating|passed|won|promoted|finally\s+got|thrilled|so\s+happy)\b", text) or (
            "!" in text and re.search(r"\b(did\s+it|made\s+it|worked|success)\b", text)
        ):
            cues.append(EmotionalCue(signal=EmotionalSignal.EXCITEMENT, confidence=0.85, reason="Achievement or celebratory vocabulary"))
        elif re.search(r"\b(glad|great|nice|happy|pleased|fun|enjoyed)\b", text):
            cues.append(EmotionalCue(signal=EmotionalSignal.HAPPINESS, confidence=0.7, reason="Positive sentiment words"))

        # 2. Sadness / Grief / Disappointment
        if re.search(r"\b(sad|depressed|crying|tears|heartbroken|grief|miss\s+them|devastated)\b", text):
            cues.append(EmotionalCue(signal=EmotionalSignal.SADNESS, confidence=0.85, reason="Sadness markers"))
        elif re.search(r"\b(disappointed|let\s+down|bummed|regret|wish\s+it\s+hadn'?t)\b", text):
            cues.append(EmotionalCue(signal=EmotionalSignal.DISAPPOINTMENT, confidence=0.75, reason="Disappointment markers"))

        # 3. Frustration / Anger
        if re.search(r"\b(furious|pissed|hate|angry|outraged)\b", text):
            cues.append(EmotionalCue(signal=EmotionalSignal.ANGER, confidence=0.8, reason="Anger markers"))
        elif re.search(r"\b(frustrated|annoyed|irritating|ugh|stuck|headache|argh)\b", text):
            cues.append(EmotionalCue(signal=EmotionalSignal.FRUSTRATION, confidence=0.75, reason="Frustration markers"))

        # 4. Anxiety / Worry / Overwhelm
        if re.search(r"\b(anxious|nervous|freaking\s+out|panicking|terrified|scared)\b", text):
            cues.append(EmotionalCue(signal=EmotionalSignal.ANXIETY, confidence=0.85, reason="Anxiety markers"))
        elif re.search(r"\b(worried|overwhelmed|stressed|dreading|tense)\b", text):
            cues.append(EmotionalCue(signal=EmotionalSignal.ANXIETY, confidence=0.75, reason="Stress and worry markers"))

        # 5. Fatigue / Exhaustion
        if re.search(r"\b(exhausted|drained|tired|burnt\s+out|sleepy|no\s+energy)\b", text):
            cues.append(EmotionalCue(signal=EmotionalSignal.FATIGUE, confidence=0.8, reason="Fatigue markers"))

        # 6. Uncertainty
        if re.search(r"\b(not\s+sure|unsure|confused|doubt|hesitant|don'?t\s+know\s+what\s+to\s+think)\b", text):
            cues.append(EmotionalCue(signal=EmotionalSignal.UNCERTAINTY, confidence=0.7, reason="Uncertainty markers"))

        # If nothing detected, mark neutral with modest confidence
        if not cues:
            cues.append(EmotionalCue(signal=EmotionalSignal.NEUTRAL, confidence=0.6, reason="No strong emotional markers"))

        return cues

    def _determine_advice_posture(
        self,
        text: str,
        intents: List[ConversationalIntent],
        cues: List[EmotionalCue],
    ) -> AdvicePosturing:
        """Apply 'listen before solving' principle."""
        # Explicit advice requested
        if ConversationalIntent.SEEKING_ADVICE in intents:
            return AdvicePosturing.ADVICE_REQUESTED

        # Pure venting: DO NOT offer unsolicited advice
        if ConversationalIntent.VENTING in intents:
            return AdvicePosturing.LISTEN_ONLY

        # Negative emotions detected or seeking emotional support -> Acknowledge first
        has_distress = any(
            c.signal in (EmotionalSignal.SADNESS, EmotionalSignal.ANXIETY, EmotionalSignal.FRUSTRATION, EmotionalSignal.FATIGUE)
            for c in cues
        )
        if has_distress or ConversationalIntent.SEEKING_EMOTIONAL_SUPPORT in intents:
            return AdvicePosturing.ACKNOWLEDGE_FIRST

        if ConversationalIntent.EXPLORING_IDEA in intents:
            return AdvicePosturing.EXPLORE_TOGETHER

        return AdvicePosturing.STANDARD

    def _determine_response_styles(
        self,
        text: str,
        intents: List[ConversationalIntent],
        cues: List[EmotionalCue],
        advice_posturing: AdvicePosturing,
        is_closing: bool,
    ) -> List[ResponseStyle]:
        """Select appropriate companion style(s)."""
        styles: List[ResponseStyle] = []

        if is_closing:
            return [ResponseStyle.CLOSING]

        # Celebratory
        has_excitement = any(c.signal in (EmotionalSignal.EXCITEMENT, EmotionalSignal.HAPPINESS) for c in cues)
        if has_excitement and ConversationalIntent.SHARING_EXPERIENCE in intents:
            styles.append(ResponseStyle.CELEBRATORY)

        # Empathetic / Listening
        if advice_posturing == AdvicePosturing.LISTEN_ONLY:
            styles.append(ResponseStyle.LISTENING)
        elif advice_posturing == AdvicePosturing.ACKNOWLEDGE_FIRST:
            styles.append(ResponseStyle.EMPATHETIC)

        # Analytical / Informative / Practical
        if ConversationalIntent.EXPLORING_IDEA in intents:
            styles.append(ResponseStyle.ANALYTICAL)
        elif ConversationalIntent.SEEKING_INFORMATION in intents or ConversationalIntent.DIRECT_QUESTION in intents:
            styles.append(ResponseStyle.INFORMATIVE)
        elif ConversationalIntent.INSTRUCTION_REQUEST in intents or ConversationalIntent.PLANNING_COMMITMENT in intents:
            styles.append(ResponseStyle.PRACTICAL)

        # Minimal greeting
        if ConversationalIntent.GREETING in intents and len(text.split()) <= 4 and not styles:
            styles.append(ResponseStyle.MINIMAL)

        if not styles:
            styles.append(ResponseStyle.CONVERSATIONAL)

        return styles

    def _determine_depth_and_question(
        self,
        text: str,
        intents: List[ConversationalIntent],
        styles: List[ResponseStyle],
        is_closing: bool,
    ) -> Tuple[ResponseDepth, bool]:
        """Determine target depth and whether follow-up questions are appropriate."""
        if is_closing:
            # Goodnight/goodbye -> minimal response, NO questions
            return ResponseDepth.MINIMAL, False

        if ResponseStyle.MINIMAL in styles:
            # Greetings like "hi" or short acknowledgements -> brief, natural question allowed
            return ResponseDepth.MINIMAL, True

        if ResponseStyle.LISTENING in styles:
            # Venting -> brief to normal, gentle validation without interrogating
            return ResponseDepth.BRIEF, False

        if ResponseStyle.EMPATHETIC in styles:
            return ResponseDepth.NORMAL, False

        if ResponseStyle.ANALYTICAL in styles or ResponseStyle.PRACTICAL in styles:
            return ResponseDepth.DETAILED, True

        if ResponseStyle.INFORMATIVE in styles:
            return ResponseDepth.NORMAL, False

        # Default conversational
        word_count = len(text.split())
        if word_count <= 3:
            return ResponseDepth.BRIEF, True

        return ResponseDepth.NORMAL, True
