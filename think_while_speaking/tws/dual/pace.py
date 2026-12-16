"""Mind pacing (MPS, arXiv 2510.09592 §3.2; StepAudio 3 Realtime §6.3): Articulation (A)
speaks only after Formulation (F) has formed new thinking since A last looked, and what A's fork
asks after F's thinking.

- ``speak_first``: the turn opens with one call that does not wait (the opener: one short,
  non-conclusive sentence, ``OPEN_NOTE``; a fixed ``opening`` replaces it);
- the first substantive (non-opener) call waits until F's new thinking has had a sentence end
  after at least ``first_think_tokens`` tokens, or reaches ``think_first_tokens`` without one
  (F may be into its next sentence when the call begins); every later call while F thinks
  waits for ``pace_tokens`` / ``pace_max_tokens`` the same way. "New" counts from where A last
  looked (``seen``, taken when a call begins), empty calls included, so every call consumes F
  progress and none is banked: an empty first call is still the first call;
- A's requests while F thinks stand in for MPS's think-incomplete SFT, which this checkpoint
  has not had: a user turn after F's thinking (closed), answered with thinking off (``speak``),
  asking A to start (or go on with) the reply in one spoken sentence, in the user's language, saying
  only what the thinking has settled (no plan, not the question again, not the conclusion of a
  reasoning or computing problem, which comes once F has closed), or nothing.
  A "first" and a "go on" form. Once F has closed, the final continuation ends F's thinking in place with
  ``FINAL_NOTE`` (``LIMIT_NOTE`` for cut-off thinking or an unmasked engine id, letting A complete
  it) and A answers in F's own answer turn: brief reasons, the conclusion last. F never sees any of
  them: its cache holds only its own thinking. The opener keeps a note too (``OPEN_NOTE``).
"""

from __future__ import annotations

from typing import Callable, Sequence

from tws.dual.config import DualConfig

# Kept short: every A call prefills it again.
SPOKEN_FORM = "不用 Markdown 和列表，公式说成能念的话。"
SPOKEN_STYLE = "回答会被朗读：用口语，" + SPOKEN_FORM  # a turn without thinking, the opener
OPEN_NOTE = "思考刚开始。先用一句话自然地回应，比如复述问题要点，不给结论或数字，说完就结束。"
# The final continuation closes F's thinking in place so A replies concisely in F's answer turn.
# Language priority: explicit user request > user's spoken query language > never the prompt/clip language.
LANGUAGE = "用户明确要求了回答语言就用那种语言，否则用用户这次提问时说的语言，不以录音素材的语言为准。"
ASK_LANGUAGE = "用我明确要求过的语言回答；没要求过，就用我原来提问时说的语言，不看这条消息和录音素材的语言。"
FINAL_NOTE = ("思考已完成。用口语简短回答，" + LANGUAGE + "用一两句话讲关键理由，最后说出结论，说完就结束；"
              "前面说过的不重复，说错了就明确纠正。")
LIMIT_NOTE = ("思考被截断了。根据已有思考尽量补完，用口语简短回答，" + LANGUAGE + "用一两句话讲关键理由，最后说出结论，"
              "说完就结束；前面说过的不重复，说错了就明确纠正。")  # lets A compute
# While F thinks, A is queried via a user turn after closed thinking (with thinking off) in the
# user's language (``MID``, selected by ``LANG_CHECK``) so replies match the caller's language and
# only speak settled intermediate facts without jumping prematurely to a final reasoning answer.
MID_RULES = ("只说思考里已经确定的内容，不自行补算；假设就说成假设；不说打算怎么做；推理或计算题的最终结论（是或否、选哪一项、"
             "最后的数值）思考完成前不说，即使已经想到也不提前说，可以先讲思考里已经推出的一步；"
             "不复述题目或用户的话，不讲回答的安排；问题本身不是问录音的，就不描述录音、声音或说话人。")
SAID_SO_FAR = "你已经对我讲到了下面回答里的地方。"
ONLY_DECIDED = "思考里决定回答哪个问题，就只讲那个问题。"
MID_FIRST = ("你上面的思考还没有完成。先用一句口语开始回答我；" + ASK_LANGUAGE + ONLY_DECIDED + MID_RULES
             + "不要开场白；思考里还没确定任何内容就直接结束。" + SPOKEN_FORM)
MID_NEXT = ("你上面的思考还没有完成，" + SAID_SO_FAR + "如果思考里又确定了新的内容，就用一句口语接着往下说；" + ASK_LANGUAGE
            + ONLY_DECIDED + MID_RULES + "不重复已讲的内容，不要开场白；没有新的就直接结束。" + SPOKEN_FORM)
MID_RULES_EN = ("Say only what the thinking has settled, without computing anything new; state assumptions as assumptions; "
                "do not say what you plan to do; for a reasoning or calculation question, do not give the final answer "
                "(yes or no, which option, the final number) before the thinking is finished, even if you already see "
                "it; you may say one step the thinking has already derived first; do not repeat the question or "
                "my words, do not talk about how you will answer; if the question is not about a recording, do not "
                "describe the recording, its sounds or speakers.")
ASK_LANGUAGE_EN = "Reply in English unless I asked for another language."
SPOKEN_FORM_EN = "No Markdown or lists; say formulas as words."
MID_FIRST_EN = ("Your thinking above is not finished yet. Start replying to me in one spoken sentence. " + ASK_LANGUAGE_EN
                + " Speak only to the question the thinking decided to answer. " + MID_RULES_EN
                + " No preamble; if the thinking has settled nothing yet, stop right away. " + SPOKEN_FORM_EN)
MID_NEXT_EN = ("Your thinking above is not finished yet. You have already told me the reply below up to where it ends. "
               "If the thinking has settled something new, go on with one spoken sentence. " + ASK_LANGUAGE_EN
               + " Speak only to the question the thinking decided to answer. " + MID_RULES_EN
               + " Do not repeat what you said, no preamble; if there is nothing new, stop right away. " + SPOKEN_FORM_EN)
MID = {"zh": (MID_FIRST, MID_NEXT), "en": (MID_FIRST_EN, MID_NEXT_EN)}  # (first, next) by the user's language
# Asked once a turn, before its first request (one greedy token, as the gate's checks): "是" = English.
LANG_CHECK = ("不算这条消息，也不看录音素材和你的思考：在这条消息之前，我提出问题时说的是英文吗？是英文回答“是”，否则回答“否”，"
              "只回答一个字。", "是")
# Taking back what A said while F thought (``correct.Correction``, ``correct_said``): checked by one
# greedy token on a fork of F, with the correction asked as a user turn.
CONFLICT_CHECK = ("你上面的思考已经完成。下面是你已经对我说出的话：「{said}」。只看同一对象、同一步骤的判断：这段话里是否有某个"
                  "事实判断，和你思考里最终保留、没有被推翻的结论相反？未说完的半句、没说到的内容、不同步骤的中间数都不算。"
                  "有回答“是”，没有回答“否”，只回答一个字。", "是")
CORRECTION_ASK = {
    "zh": ("你上面的思考已经完成。下面是我已经听到的你的部分回答：「{said}」。按你思考里最终保留的结论，用一句口语更正"
           "其中和结论相反的那个事实判断（同一对象、同一步骤）：在这一句里说清刚才哪里说错了，并说出正确的内容。"
           "不要补完结尾没说完的半句，不重复其他内容，不讲理由。用中文，不用 Markdown 和列表。"),
    # Keep English corrections concise (under twenty words) so they do not restate full reasoning.
    "en": ("Your thinking above is finished. Here is the part of your answer I have already heard: \"{said}\". Going "
           "by the conclusion your thinking finally kept, correct it in one short spoken sentence of at most twenty "
           "words: if it gives a final answer your thinking rejected, correct that answer; otherwise correct the one "
           "factual claim that contradicts your thinking. Say plainly that it was wrong and give what is right. Do "
           "not repeat what you said, finish an unfinished sentence or give reasons. Reply in English unless I asked "
           "for another language; no Markdown or lists."),
}
CORRECTION_TOKENS, FINISH_TOKENS = 64, 128  # the sentence's cap; final tokens waited for a sentence end
# the content gate (``speak.Articulation._gate``): each check is answered by one greedy token and must be the
# word paired with it. ANS asks whether the text announces the answer (checking only what it says,
# not whether the thinking supports it); FAITH checks whether it faithfully reflects settled thinking.
CHECK_PRE = "你上面的思考还没有完成。"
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
THOUGHT_END = "。！？；!?;\n"  # plus "." when it does not follow a digit (F may think in English; 3.14)
WINDOW = 8  # tokens detokenized to find the character the last token completes


def ends_thought(detokenize: Callable[[Sequence[int]], str], ids: Sequence[int]) -> bool:
    """Whether the last of ``ids`` completes a sentence end (or a line break)."""
    tail = ids[-WINDOW:]
    before = detokenize(tail[:-1]).rstrip("�")
    text = detokenize(tail).rstrip("�")
    new = text[len(before):] if text.startswith(before) else text[-1:]
    return any(ch in THOUGHT_END or (ch == "." and not (before + new[:i])[-1:].isdigit()) for i, ch in enumerate(new))


class Pace:
    """Where A last looked into F's thinking, and whether F has thought enough since."""

    def __init__(self, config: DualConfig, speak_first: bool) -> None:
        self.config, self.speak_first = config, speak_first
        self.seen = 0  # F tokens visible to the last A call
        self.boundary = 0  # F tokens up to the latest sentence end
        self.opened = not speak_first  # the opener (speak_first) has begun
        self.calls = 0  # substantive A calls while F was thinking

    def observe(self, detokenize: Callable[[Sequence[int]], str], think_ids: Sequence[int]) -> None:
        """Called after every F token."""
        if ends_thought(detokenize, think_ids):
            self.boundary = len(think_ids)

    def reason(self, thought: int) -> str | None:
        """Why A may speak now with ``thought`` F tokens, or None while it must wait."""
        c = self.config
        if not self.opened:
            return "speak_first"
        if self.calls == 0:
            need, cap = c.first_think_tokens, c.policy.think_first_tokens
        else:
            need, cap = c.pace_tokens, c.pace_max_tokens
        if self.boundary - self.seen >= need:
            return "boundary"
        return "cap" if thought - self.seen >= cap else None

    def open(self, thought: int) -> None:
        """The opener began seeing ``thought`` F tokens (or a fixed opening stands for it)."""
        self.opened, self.seen = True, thought

    def consume(self, thought: int) -> int:
        """A substantive call began seeing ``thought`` F tokens; returns how many were new to it."""
        new, self.seen = thought - self.seen, thought
        self.calls += 1
        return new
