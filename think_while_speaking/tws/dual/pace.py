"""Mind pacing (MPS, arXiv 2510.09592 §3.2; StepAudio 3 Realtime §6.3): Articulation (A)
speaks only after Formulation (F) has formed new thinking since A last looked, and what A's fork
asks at the end of F's thinking (Way A: in-place ``</think>`` closure compatible with standard
``vLLM-Omni`` / ``SGLang-Omni`` ``/v1/chat/completions`` ``continue_final_message``).

- ``speak_first``: the turn opens with one model-generated opener (``OPEN_NOTE`` in a trailing
  user turn + ``OPEN_THINK_GUARD`` inside closed ``<think>``, zero hardcoded scripts) in parallel
  with Formulation;
- the first substantive (non-opener) call waits until F's new thinking has had a sentence end
  after at least ``first_think_tokens`` tokens, or reaches ``think_first_tokens`` without one;
  every later call while F thinks waits for ``pace_tokens`` / ``pace_max_tokens`` the same way.
  "New" counts from where A last looked (``seen``), empty calls included, so none is banked;
- while F thinks, every A call forks F's prefix and closes ``<think>`` in place with ``MID_FIRST``
  or ``MID_NEXT`` (keeping the default chat template intact and hitting the engine's prefix cache
  on all audio and F thinking tokens), then continues from the answer spoken so far;
- once F has closed, the final continuation closes F's thinking in place with ``FINAL_NOTE``
  (or ``LIMIT_NOTE`` when cut off) and finishes in F's own answer turn. F never sees any note.
"""

from __future__ import annotations

import re
from typing import Callable, Sequence

from tws.dual.config import DualConfig

# Kept short: every A call prefills it after F's cached thinking prefix.
SPOKEN_FORM = "不用 Markdown 和列表，公式说成能念的话。"
SPOKEN_STYLE = "回答会被朗读：用口语，" + SPOKEN_FORM
# Natural dynamic speak_first opener prompt (no hardcoded filler; avoids exam-question framing
# that could induce fabricated problems on casual voice turns).
OPEN_NOTE = (
    "思考刚开始。只围绕用户刚刚实际说的内容，用用户说的语言（除非用户指定了语言）自然回应一句极短的口语（8到18个字，以标点收尾）；"
    "如果是闲聊、打招呼或表达情绪，顺着对方的话自然接一句；如果是需要分析或计算的问题，先顺着对方提到的话题自然切入（勿照抄原话），"
    "不提前给结论或数字，绝不编造用户没提过的话题或题目，说完这句立刻结束。"
)
OPEN_THINK_GUARD = (
    "思考刚开始。只顺着用户刚才实际说的话自然回应一句极短口语并带标点结束，绝不编造用户没提过的题目或内容；"
    "若是分析计算问题先不给结论或数字。"
)
LANGUAGE = "用户明确要求了回答语言就用那种语言，否则用用户这次提问时说的语言，不以录音素材的语言为准。"
FINAL_NOTE = ("思考已完成。用口语简短回答，" + LANGUAGE + "用一两句话讲关键理由，最后说出结论，说完就结束；"
              "前面说过的不重复，说错了就明确纠正。")
FINAL_NOTE_AFTER_OPENER = (
    "思考已完成。你刚才只说了开头一句话，请直接顺着把真正想回复的内容用口语简短讲完，切勿留空，也不要重复刚才的开头；"
    + LANGUAGE + "如果刚才说偏或说错了就明确纠正。"
)
LIMIT_NOTE = ("思考被截断了。根据已有思考尽量补完，用口语简短回答，" + LANGUAGE + "用一两句话讲关键理由，最后说出结论，"
              "说完就结束；前面说过的不重复，说错了就明确纠正。")
LIMIT_NOTE_AFTER_OPENER = (
    "思考达到上限并已截断。你刚才只说了开头一句话，请根据已有思考直接把回复用口语简短讲完，切勿留空，不重复开头；"
    + LANGUAGE + "说偏或说错了就明确纠正。"
)
MID_NO_TOOL = "思考完成前不要调用工具。"
FINAL_NOTE_TOOLS = ("思考已完成。如果需要调用工具就按格式发起工具调用，调用前可简短口语告知用户；否则用口语简短回答，"
                    + LANGUAGE + "前面说过的不重复，说错了就明确纠正。")
LIMIT_NOTE_TOOLS = ("思考被截断了。如果需要调用工具就按格式发起工具调用，否则根据已有思考尽量补完，用口语简短回答，"
                    + LANGUAGE + "前面说过的不重复，说错了就明确纠正。")
# Way A mid-thought notes: appended in place at the end of F's <think> prefix before </think>,
# keeping the default chat template and 100% prefix-cache hit on audio + F's reasoning.
PIVOT_DRIFT = "如果前面已说的话偏离了思考里的正题，立刻简短转回思考真正要回应的内容，绝不顺着偏题前文继续编；"
MID_RULES = ("只说思考里已经确定的内容，不自行补算；假设就说成假设；不说打算怎么做；推理或计算题的最终结论（是或否、选哪一项、"
             "最后的数值）思考完成前不说，即使已经想到也不提前说，可以先讲思考里已经推出的一步；"
             "不复述题目或用户的话，不讲回答的安排；问题本身不是问录音的，就不描述录音、声音或说话人。")
ONLY_DECIDED = "思考里决定回答哪个问题，就只讲那个问题。"
MID_FIRST = ("思考尚未完成。先用一句口语开始回答用户；" + LANGUAGE + ONLY_DECIDED + MID_RULES
             + "不要开场白；思考里还没确定任何内容就直接结束，什么也不说。")
MID_NEXT = ("思考尚未完成，你已经对用户说出了下面回答里的内容。如果思考里又确定了新的内容，就用一句口语接着往下说；"
            + LANGUAGE + ONLY_DECIDED + PIVOT_DRIFT + MID_RULES + "不重复已讲的内容，不要开场白；没有新内容就直接结束，什么也不说。")

# Optional post-think contradiction check & correction (``correct.Correction``, ``correct_said``).
CONFLICT_CHECK = ("思考已完成。你已经对用户说出的话是：「{said}」。只看同一对象、同一步骤的判断：这段话里是否有某个"
                  "事实判断，和你思考里最终保留、没有被推翻的结论相反？未说完的半句、没说到的内容、不同步骤的中间数都不算。"
                  "有回答“是”，没有回答“否”，只回答一个字。", "是")
CORRECTION_ASK = ("思考已完成。用户已经听到的你的部分回答是：「{said}」。按你思考里最终保留的结论，用一句简短口语更正"
                  "其中和结论相反的那个事实判断（同一对象、同一步骤）：在这一句里说清刚才哪里说错了，并说出正确的内容。"
                  "不要补完结尾没说完的半句，不重复其他内容，不讲理由。" + LANGUAGE)
CORRECTION_TOKENS, FINISH_TOKENS = 64, 128

# English control prompts (aligned with bilingual vLLM-Omni evaluation protocol).
SPOKEN_FORM_EN = "No Markdown or lists; say formulas as natural spoken words."
SPOKEN_STYLE_EN = "Your reply will be read aloud: speak naturally. " + SPOKEN_FORM_EN
OPEN_NOTE_EN = (
    "Thinking has just begun. Respond ONLY to what the user actually said in one very short spoken sentence or clause "
    "(6-14 words, ending with punctuation, in the user's language unless another was requested). "
    "If it is casual chat or emotion, reply naturally to what they said; if it is a question requiring analysis, "
    "briefly frame the topic they brought up in your own words without giving any conclusion, verdict, or number yet. "
    "Never invent a problem, topic, or numbers the user did not mention; stop right after this short sentence."
)
OPEN_THINK_GUARD_EN = (
    "Thinking has just started. Respond briefly and naturally ONLY to what the user actually said, ending cleanly with "
    "punctuation; never invent unmentioned topics or problems, and do not give any reasoning conclusion or number yet."
)
FINAL_NOTE_EN = (
    "Thinking is complete. Answer briefly in spoken words: give the key reason in one or two sentences, state the "
    "conclusion, and stop. Do not repeat what you already said; if anything said earlier was wrong, clearly correct it."
)
FINAL_NOTE_AFTER_OPENER_EN = (
    "Thinking is complete. You have only spoken a brief opening line; continue directly in natural spoken words to "
    "finish your actual reply concisely without stopping empty or repeating the opening (clearly correct anything "
    "earlier that drifted or was wrong)."
)
FINAL_NOTE_TOOLS_EN = (
    "Thinking is complete. If an available tool is needed to look up or perform the request, invoke the tool directly; "
    "otherwise answer briefly in spoken words with the key reason and conclusion, without repeating what you already "
    "said (correcting any earlier mistake clearly)."
)
LIMIT_NOTE_EN = (
    "Thinking hit its limit and stopped. Complete the answer concisely from what you have in spoken words, give the "
    "conclusion, and stop. Do not repeat what was already said; correct any earlier mistake clearly."
)
LIMIT_NOTE_AFTER_OPENER_EN = (
    "Thinking hit its limit and stopped. You have only spoken a brief opening line; continue directly from what you "
    "have to finish your reply concisely without stopping empty or repeating the opening (correcting any earlier drift)."
)
LIMIT_NOTE_TOOLS_EN = (
    "Thinking hit its limit and stopped. If an available tool is needed to verify or act, invoke the tool directly; "
    "otherwise complete the answer concisely in spoken words from what you have without repeating what was already "
    "said (correcting any earlier mistake clearly)."
)
MID_NO_TOOL_EN = " Do not call any tool before thinking finishes."
ONLY_DECIDED_EN = "Speak only to what the thinking decided to address. "
PIVOT_DRIFT_EN = (
    "If what you said earlier drifted off-topic from your thinking, pivot right back to what your thinking intends "
    "instead of continuing the mistake; "
)
MID_RULES_EN = (
    "Say only what the thinking has already settled, without computing anything new; state assumptions as assumptions; "
    "do not say what you plan to do; for a reasoning or calculation question, do not give the final answer "
    "(yes or no, which option, or the final number) before thinking finishes, even if you already see it; "
    "you may state one step already derived; do not repeat the question or talk about how you will answer."
)
# The model reads "stop" or "pause" in a mid-thought note as something to tell the user ("I can't continue this
# reasoning"), and the final continuation then has to go on from that sentence. So the notes say whose thinking
# this is, ask for a step of the answer, and name the empty reply as a reply.
MID_NO_META_EN = (
    " Speak only about the user's question itself: never mention the thinking, never say that you cannot continue "
    "or answer, and never ask the user for anything."
)
MID_FIRST_EN = (
    "(Thinking is still in progress and goes on after this; the user cannot see it. Now say one short spoken "
    "sentence to the user that shares a step the thinking above has already worked out. "
    + ONLY_DECIDED_EN + MID_RULES_EN + MID_NO_META_EN + " If no step is worked out yet, reply with nothing. "
    + SPOKEN_FORM_EN + ")"
)
MID_NEXT_EN = (
    "(Thinking is still in progress and goes on after this; the user cannot see it. Continue the partial reply "
    "below with one short spoken sentence that shares a step newly worked out above, without repeating anything. "
    + ONLY_DECIDED_EN + PIVOT_DRIFT_EN + MID_RULES_EN + MID_NO_META_EN
    + " If no new step is worked out, reply with nothing. " + SPOKEN_FORM_EN + ")"
)

PROMPTS_BY_LANG: dict[str, dict[str, str]] = {
    "zh": {
        "SPOKEN_FORM": SPOKEN_FORM, "SPOKEN_STYLE": SPOKEN_STYLE,
        "OPEN_NOTE": OPEN_NOTE, "OPEN_THINK_GUARD": OPEN_THINK_GUARD,
        "FINAL_NOTE": FINAL_NOTE, "FINAL_NOTE_AFTER_OPENER": FINAL_NOTE_AFTER_OPENER,
        "FINAL_NOTE_TOOLS": FINAL_NOTE_TOOLS, "LIMIT_NOTE": LIMIT_NOTE,
        "LIMIT_NOTE_AFTER_OPENER": LIMIT_NOTE_AFTER_OPENER, "LIMIT_NOTE_TOOLS": LIMIT_NOTE_TOOLS,
        "MID_NO_TOOL": MID_NO_TOOL, "MID_FIRST": MID_FIRST, "MID_NEXT": MID_NEXT,
    },
    "en": {
        "SPOKEN_FORM": SPOKEN_FORM_EN, "SPOKEN_STYLE": SPOKEN_STYLE_EN,
        "OPEN_NOTE": OPEN_NOTE_EN, "OPEN_THINK_GUARD": OPEN_THINK_GUARD_EN,
        "FINAL_NOTE": FINAL_NOTE_EN, "FINAL_NOTE_AFTER_OPENER": FINAL_NOTE_AFTER_OPENER_EN,
        "FINAL_NOTE_TOOLS": FINAL_NOTE_TOOLS_EN, "LIMIT_NOTE": LIMIT_NOTE_EN,
        "LIMIT_NOTE_AFTER_OPENER": LIMIT_NOTE_AFTER_OPENER_EN, "LIMIT_NOTE_TOOLS": LIMIT_NOTE_TOOLS_EN,
        "MID_NO_TOOL": MID_NO_TOOL_EN, "MID_FIRST": MID_FIRST_EN, "MID_NEXT": MID_NEXT_EN,
    },
}

_CJK_RE = re.compile(r"[\u3400-\u9fff]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def detect_lang(explicit: str | None = None, history_text: str = "", thought: str = "") -> str:
    """Resolve control-prompt language (``"zh"`` or ``"en"``), defaulting to ``"zh"``."""
    if explicit:
        return "en" if explicit.strip().lower().startswith("en") else "zh"
    if history_text:
        if _CJK_RE.search(history_text):
            return "zh"
        if _LATIN_RE.search(history_text):
            return "en"
    if thought:
        if _CJK_RE.search(thought):
            return "zh"
        if len(_LATIN_RE.findall(thought)) >= 3:
            return "en"
    return "zh"


def prompt_note(name: str, lang: str = "zh") -> str:
    """Look up a control prompt by ``name`` for ``lang`` (``"zh"`` or ``"en"``)."""
    table = PROMPTS_BY_LANG["en" if (lang or "").strip().lower().startswith("en") else "zh"]
    return table[name]

# Optional content gate checks (``speak.Articulation._gate``).
CHECK_PRE = "思考尚未完成。"
CHECKS = (
    (CHECK_PRE + "现在只检查候选内容，不解答原题。结合原题和已说前文，候选是否在把原题所求的结果或其中一项当作答案告诉用户？"
     "答案正确或错误都算，直接说出或用指代等方式表达都算，只加“可能”“应该”等措辞也算。明确转述题目、提出待验证的假设，"
     "或保留条件的分支分析，不算发布答案。只判断候选新增的内容。发布了答案回答“是”，没有回答“否”，只回答一个字。\n{said}候选：「{cand}」",
     "否"),
    (CHECK_PRE + "现在只检查候选内容，不继续解题，也不要凭已知答案补充依据。结合已说前文，候选是否忠实转述了上面思考里已经写明、"
     "截至当前未被推翻的内容？题目条件和引语可以复述；作为事实讲的推理结果必须已有明确支持；假设、计划和分支结果必须保留原来的"
     "条件与不确定性。翻译和口语改写可以，新增推导、漏掉条件、把猜测说成事实不可以。全部符合回答“是”，否则回答“否”，只回答一个字。"
     "\n{said}候选：「{cand}」",
     "是"),
)
CHECK_SAID = "已说前文：「{said}」\n"
THOUGHT_END = "。！？；!?;\n"  # plus "." when it does not follow a digit (3.14)
WINDOW = 8


def ends_thought(detokenize: Callable[[Sequence[int]], str], ids: Sequence[int]) -> bool:
    """Whether the last of ``ids`` completes a sentence end (or a line break)."""
    tail = ids[-WINDOW:]
    before = detokenize(tail[:-1]).rstrip("\ufffd")
    text = detokenize(tail).rstrip("\ufffd")
    new = text[len(before):] if text.startswith(before) else text[-1:]
    return any(ch in THOUGHT_END or (ch == "." and not (before + new[:i])[-1:].isdigit()) for i, ch in enumerate(new))


class Pace:
    """Where A last looked into F's thinking, and whether F has thought enough since."""

    def __init__(self, config: DualConfig, speak_first: bool) -> None:
        self.config, self.speak_first = config, speak_first
        self.seen = 0
        self.boundary = 0
        self.opened = not speak_first
        self.calls = 0

    def observe(self, detokenize: Callable[[Sequence[int]], str], think_ids: Sequence[int]) -> None:
        if ends_thought(detokenize, think_ids):
            self.boundary = len(think_ids)

    def reason(self, thought: int) -> str | None:
        c = self.config
        if not self.opened:
            return "speak_first"
        need, cap = (c.first_think_tokens, c.policy.think_first_tokens) if self.calls == 0 else (c.pace_tokens, c.pace_max_tokens)
        if self.boundary - self.seen >= need:
            return "boundary"
        return "cap" if thought - self.seen >= cap else None

    def open(self, thought: int) -> None:
        self.opened, self.seen = True, thought

    def consume(self, thought: int) -> int:
        new, self.seen = thought - self.seen, thought
        self.calls += 1
        return new
