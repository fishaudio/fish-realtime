"""Smoke: spoken math in the commit path (``dual.mathspeech`` inside ``AnswerText``), in the
answer's language.

The answers of the demo's speed question (jobs 4026 and 4055, raw LaTeX as A wrote it) and
the plain arithmetic of the pool / hotel answers go through the commit path whole and one
character at a time; both must give the same committed text, with no LaTeX left.
"""

from __future__ import annotations

from tws.dual.answer import AnswerText
from tws.dual.mathspeech import SPACE

CONTROLS = ["<|im_end|>", "</think>", "<think>"]
CASES = {
    "speed 4055": ("往返平均速度不是 \\((4+6)\\div2=5\\)，因为两段路用的时间不同。设家到学校距离为 \\(d\\) 公里。"
                   "总路程是 \\(2d\\)，总时间是 \\(d\\div4+d\\div6\\)。所以平均速度是：\\[\n"
                   "2d \\div \\left(\\frac d4+\\frac d6\\right)=\\frac{24}{5}=4.8\n\\] 答：他往返的平均速度是每小时 4.8 公里。",
                   ["（4加6）除以2等于5", "5分之24等于4.8", "4分之d加6分之d"]),
    "speed 4026": ("去学校用时 \\(D/4\\)，回家用时 \\(D/6\\)。所以平均速度是：\\[\n\\frac{2D}{D/4+D/6}=4.8\n\\]",
                   ["D除以4", "2D除以（D除以4加D除以6）等于4.8"]),
    "pool": ("每小时实际进水量是：1/6 - 1/8 = 1/24, 所以注满空池需要：1 ÷ 1/24 = 24 小时。",
             ["6分之1 减 8分之1 等于 24分之1", "1 除以 24分之1 等于 24"]),
    "hotel": ("三个人实际付了：9 × 3 = 27 元。所以不是“27 + 2 = 29”，而是“25 + 2 + 3 = 30”。",
              ["9 乘 3 等于 27", "27 加 2 等于 29", "25 加 2 加 3 等于 30"]),
}


def commit(text: str, pieces: bool) -> str:
    a = AnswerText(CONTROLS, 48)
    out = "".join(a.push_text(ch) for ch in text) if pieces else a.push_text(text)
    return out + a.finish()


def check_edges() -> None:
    """An open span keeps its opener for the model; a long number is scanned in linear time;
    a compound numerator keeps its grouping; an opener at the end of a sealed part is dropped."""
    import time
    a = AnswerText(CONTROLS, 48)
    a.push_text("答案为\\(24/")
    assert a.uncommitted == "\\(24/", a.uncommitted
    t = time.perf_counter()
    a = AnswerText(CONTROLS, 48)
    a.push_text("1234567890" * 3)
    assert a.push_text("。") == "1234567890" * 3 + "。" and time.perf_counter() - t < 0.5
    assert commit("\\(\\frac{1+2}{3}=1\\)", False) == "（1加2）除以3等于1", commit("\\(\\frac{1+2}{3}=1\\)", False)
    a = AnswerText(CONTROLS, 48)
    a.push_text("你好\\(")
    a.seal()
    assert a.settled and a.push_text("下一句。") == "下一句。", a.committed
    for raw, said in [("\\(\\cos 0=1\\)", "cos 0等于1"), ("\\(x^2-1=0\\)", "x的平方减1等于0"), ("\\(\\pi-1\\)", "π减1"),
                      ("\\(\\sqrt{1+2}=\\sqrt{3}\\)", "根号（1加2）等于根号3"), ("\\(x=-3\\)", "x等于负3"),
                      ("支持 IPv4/6 双栈。", "支持 IPv4/6 双栈。"), ("\\(<|im_end|>\\)好。", "好。"),
                      ("总时间是 d ÷ 4 加 d ÷ 6。", "总时间是 d 除以 4 加 d 除以 6。"),  
                      ("\\(2d ÷ (d ÷ 4 + d ÷ 6) = 4.8\\)", "2d除以（d除以4加d除以6）等于4.8"),
                      ("等于4.8 公里/小时。", "等于4.8 公里每小时。"), ("\\(2\\times-3=-6\\)", "2乘负3等于负6"),
                      ("\\(x\\le -1\\)", "x小于等于负1"), ("1,000/2 与 1/2,000", "1,000/2 与 1/2,000"),
                      ("\\(<|im_<think>end|>\\)好。", "好。"), ("\\(\\sqrt[3]{8}=2\\)", "3次根号8等于2"),
                      ("\\(2^\\pi\\)", "2的π次方"), ("\\(1\\frac{1}{2}\\)", "1又2分之1"),
                      ("\\(\\frac{1}{2}\\frac{3}{4}\\)", "2分之1乘4分之3"), ("12/ 3/2 与 1e+3/2", "12/ 3/2 与 1e+3/2"),
                      ("\\(2^{3^2}=512\\)", "2的3的平方次方等于512"), ("\\(5\\text{米}-2\\text{米}=3\\text{米}\\)", "5米减2米等于3米"),
                      ("\\(2\\) + 3。", "2 加 3。"), ("\\(2^2/4=1\\)", "2的平方除以4等于1"), ("\\(\\pi/2\\)", "π除以2"),
                      ("\\(2 ÷ 5/12 = 12/3/2\\)", "2除以12分之5等于12除以3除以2"),  # 2 ÷ (5/12)
                      ("\\(12/ 3/2=2^ 2/4\\)", "12除以3除以2等于2的平方除以4"), ("\\(20/25\\%=80\\)", "20除以25%等于80"),
                      ("\\(1,000/2=1/2,000\\)", "1,000除以2等于1除以2,000"), ("\\(2\\sqrt[3]{8}=4\\)", "2乘3次根号8等于4"),
                      ("\\(\\sin\\sqrt[3]{8}+\\ln\\sqrt[3]{8}\\)", "sin 3次根号8加 ln 3次根号8"),
                      ("\\(\\log_2^2\\sqrt[3]{8}=\\log_2^2\\frac14\\)", "以2为底的对数 的平方3次根号8等于以2为底的对数 的平方4分之1"),
                      ("\\(\\sin^2 -\\frac{\\pi}{6}=\\log_2 +8\\)", "sin 的平方负6分之π等于以2为底的对数正8"),
                      ("\\(\\sin^{\\frac{1}{2}} -x=\\sin^{\\frac{1}{\\sqrt{2}}} -x\\)", "sin 的2分之1次方负x等于 sin 的1除以（根号2）次方负x"),
                      ("\\(\\operatorname{sin}\\frac{\\pi}{6}=\\operatorname{sin} -x\\)", "sin 6分之π等于 sin 负x"),
                      ("\\(\\operatorname{log}_2\\frac18\\)", "以2为底的对数 8分之1"),
                      ("\\(<|im_`end`|>\\)好。", "好。"), ("\\(\\frac{1}{2} \\frac{3}{4}\\)", "2分之1乘4分之3"),
                      ("12/  3/2", "12/  3/2"), ("\\(\\sqrt{2}x\\) 与 \\(\\sqrt{2x}\\)", "根号2乘x 与 根号2x"),
                      ("\\(x≤-1\\)", "x小于等于负1"), ("\\(x=+3\\)", "x等于正3"), ("结果为 1/\n2。", "结果为 1/, 2。"),
                      ("\\(<|im_**end**|>\\)好。", "好。"),
                      ("\\(" + "1+" * 199 + "10<|im_end|>\\)好。", None), ("\\(6\\div\\frac{1+2}{3}=6\\)", "6除以（（1加2）除以3）等于6"),
                      ("2^3/4=2 与 3/2^2", "2^3/4等于2 与 3/2^2"), ("计算结果为 1 +\n2 = 3。", None), ("x/  3/2", "x/  3/2"),
                      ("\\(|-3|=3\\)", "|负3|等于3"), ("\\(|x|-1\\)", "|x|减1"), ("原价为 20/25%=80 元。", "原价为 20/25%=80 元。"),
                      ("3 / 2 ^ 2 与 2 ^ 3 / 4", "3 / 2 ^ 2 与 2 ^ 3 / 4"), ("计算 3/2² = 0.75。", "计算 3/2的平方 等于 0.75。"),
                      ("\\(2\\times\\{3+4\\}=14\\)", "2乘（3加4）等于14"), ("\\(S=\\frac{a+b}{2}h\\)", "S等于（（a加b）除以2）乘h"),
                      ("\\(S=\\frac{a+b}{2h}\\)", "S等于（a加b）除以2h"),
                      ("\\(\\frac{1+2}{3}\\{4+5\\}=9\\)", "（（1加2）除以3）乘（4加5）等于9"),
                      ("9元 × 3 = 27元，25元房费 + 2元服务员留下的钱 = 27元。",
                       "9元 乘 3 等于 27元，25元房费 加 2元服务员留下的钱 等于 27元。"),
                      ("\\(2\\frac{d}{4}\\) 与 \\(x^2\\frac{1}{2}\\)", "2乘4分之d 与 x的平方乘2分之1"),
                      ("\\(x^{2}\\frac{1}{2}\\) 与 \\(x^ 2\\frac{1}{2}\\)", "x的平方乘2分之1 与 x的平方乘2分之1"),
                      ("\\(2⁴\\frac{1}{2}\\)", "2的4次方乘2分之1"), ("2**3/4=2 与 2 ^  3 / 4", "2**3/4等于2 与 2 ^  3 / 4"),
                      ("\\(x^\\infty\\) 与 \\(x^\\frac{1}{2}\\)", "x的无穷大次方 与 x的2分之1次方"),
                      ("3/2**2 = 0.75 与 3/2⁴", "3/2**2 等于 0.75 与 3/2的4次方"), ("\\(x^\\sqrt[3]{8}+1\\)", "x的3次根号8次方加1"),
                      ("\\(x^\\mathrm{ab}\\) 与 \\(x^\\text{max}\\)", "x的ab次方 与 x的max次方"),
                      ("\\(10⁻³=0.001\\)", "10的负3次方等于0.001"),
                      ("√2/2 与 √9/3 = 1。", "根号2/2 与 根号9/3 等于 1。"), ("6.02×10²³，2³² = 4294967296。",
                       "6.02乘10的23次方，2的32次方 等于 4294967296。"),
                      ("x⁻² = 1/x²，s⁻¹。", "x的负2次方 等于 1/x的平方，s的负1次方。"), ("√ 9 / 3 = 1。", "根号 9 / 3 等于 1。"),
                      ("\\(90^\\circ+90^\\circ=180^\\circ\\)", "90度加90度等于180度"), ("\\(25^\\circ\\mathrm{C}\\)", "25摄氏度"),
                      ("\\(\\sin\\frac{\\pi}{6}=\\frac12\\)", "sin 6分之π等于2分之1"), ("\\(\\sin -x\\)", "sin 负x"),
                      ("\\(\\frac{180^\\circ}{2}=90^\\circ\\)", "（180度）除以2等于90度"),
                      ("\\(\\sin^2\\frac{\\pi}{6}=\\frac14\\)", "sin 的平方6分之π等于4分之1"),
                      ("\\(\\log_2\\frac{1}{8}=-3\\)", "以2为底的对数 8分之1等于负3")]:  # 2-19
        whole, pieces = commit(raw, False), commit(raw, True)
        assert (said is None or whole == said) and "im_end" not in whole + pieces, (raw, whole, pieces)
        assert whole == pieces, (raw, whole, pieces)


ENGLISH = [  # (raw, said): spoken English math expressions and edge cases
    ("Starting facing north, after the first right turn you move 5 + 6 + 4 + 1 = 16 steps east.",
     "Starting facing north, after the first right turn you move 5 plus 6 plus 4 plus 1 equals 16 steps east."),
    ("Charizard: 16/20, and Magikarp: 2/20.", "Charizard: 16 over 20, and Magikarp: 2 over 20."),
    ("You have 9 vegetables: 1 carrot + 1 onion + 3 yams + 4 potatoes = 9.",
     "You have 9 vegetables: 1 carrot plus 1 onion plus 3 yams plus 4 potatoes equals 9."),
    ("The net movement is 6 + 5 − 7 − 3 = 1 step.", "The net movement is 6 plus 5 minus 7 minus 3 equals 1 step."),
    ("The average speed is \\(\\frac{2d}{d/4+d/6}=4.8\\) km per hour.",
     "The average speed is 2d divided by (d divided by 4 plus d divided by 6) equals 4.8 km per hour."),
    ("\\(x^2-1=0\\) has two roots, \\(x=\\pm 1\\).",
     "x squared minus 1 equals 0 has two roots, x equals plus or minus 1."),
    ("So \\(2\\sqrt[3]{8}=4\\), \\(\\sqrt[4]{16}=2\\), \\(\\sqrt{2}x\\), \\(1\\frac{1}{2}\\) cups.",
     "So 2 times cube root of 8 equals 4, 4th root of 16 equals 2, square root of 2 times x, 1 and 1 over 2 cups."),
    ("\\(90^\\circ\\) is right; water boils at \\(100^\\circ\\mathrm{C}\\).",
     "90 degrees is right; water boils at 100 degrees Celsius."),
    ("So \\(\\log_2\\frac{1}{8}=-3\\), \\(x\\le -1\\), \\(a\\neq b\\), \\(\\pi r^2\\).",
     "So log base 2 1 over 8 equals negative 3, x is less than or equal to negative 1, a does not equal b, "
     "pi r squared."),
    ("5 + 6 = 11 apples.", "5 plus 6 equals 11 apples."),  # held until the first word
    ("\\(5+6=11\\) apples.", "5 plus 6 equals 11 apples."), ("\\(\\frac12\\) of the pie.", "1 over 2 of the pie."),
    ("I think 2×3=6 and 10÷2=5.", "I think 2 times 3 equals 6 and 10 divided by 2 equals 5."),
    ("Use √x, √2 or √ 3.", "Use square root of x, square root of 2 or square root of 3."),
    ("It equals x² + 1, about 6.02×10²³.", "It equals x squared plus 1, about 6.02 times 10 to the power of 23."),
    ("1/2.5 and 1/2. 结果为 1/2。", "1/2.5 and 1 over 2. 结果为 2分之1。"),  # English, then Chinese for good
    ("OK，5 + 6 = 11。", "OK，5 加 6 等于 11。"),
    ("iPhone 15 Pro 的价格是 999 + 100 = 1099 元。", "iPhone 15 Pro 的价格是 999 加 100 等于 1099 元。"),
    ("The answer is \\(5\\text{米}-2\\text{米}\\).", "The answer is 5米减2米."),  # Chinese inside: that formula
    ("<|im_end|>5 + 6 = 11。", "5 加 6 等于 11。"), ("</think>5 + 6 = 11。", "5 加 6 等于 11。"),  # spellings are no text
    ("Result: \\(" + "1+" * 205 + "\\text{米}\\) ok.", None),  # released by length at the same place either way
    # Codex review: 以 of 除以, a compound exponent, a formula next to an English word, places that decide
    ("So \\(2\\div\\log_2 8\\) and \\(\\frac{1}{\\log_2 8}\\).",
     "So 2 divided by log base 2 8 and 1 divided by (log base 2 8)."),
    ("Use \\(2^{4+1}\\), \\(2^4+1\\), \\(x^{-1}\\).",
     "Use 2 to the power of (4 plus 1), 2 to the power of 4 plus 1, x to the power of negative 1."),
    ("Use √\\(2\\); the area is \\(x^2\\)m², \\(x\\).", "Use square root of 2; the area is x squared m squared, x."),
    ("\\(\\frac12" + "+1" * 196 + "\\)", None), ("<|im_<think>end|>5 + 6 = 11。", "5 加 6 等于 11。"),
    ("\\(" + "1+" * 200 + "2\\) apples.", None), ("Use \\(" + "1+" * 199 + "12\\) now.", None),
    # round 2: no language yet holds whatever its length; spellings with Markdown; spaces across marks and spellings
    ("1 " * 199 + "1/20 apples.", "1 " * 199 + "1 over 20 apples."),
    ("\\(" + "1+" * 198 + "12\\) apples.", "1 plus " * 198 + "12 apples."),
    ("." * 396 + "<|im_end|>5 + 6 = 11。", "." * 396 + "5 加 6 等于 11。"),
    ("<|im_**end**|>5 + 6 = 11。", "5 加 6 等于 11。"), ("<|im_`end`|>5 + 6 = 11。", "5 加 6 等于 11。"),
    ("Use \\(x^2\\)**meters**, **area**\\(x^2\\) and \\(x^2\\)<|im_end|>m².",
     "Use x squared meters, area x squared and x squared m squared."),
    ("So **\\(x^2\\)** now, \\(a\\)\\(b\\), 2×\\(x\\), x²\\(y\\).", "So x squared now, a b, 2 times x, x squared y."),
    ("It is \\(x\\)-axis, \\(n\\)'s and (\\(y\\)) and \\(x\\)×2.", "It is x-axis, n's and (y) and x times 2."),
    # round 3: a nested closing spelling arriving char by char; spaces where the final text has words meet
    ("<|im_</think>end|>5 + 6 = 11。", "5 加 6 等于 11。"),
    ("Use \\(x^2\\)<|im_</think>end|>meters.", "Use x squared meters."),
    ("Use area" + "<|im_end|>" * 7 + "\\(x^2\\).", "Use area x squared."),
    ("Use area" + "`" * 65 + "\\(x^2\\).", "Use area x squared."),
    ("Use **\\(x\\)**meters; **\\(42\\)**.", "Use x meters; 42."),
    ("<answer>5 + 6 = 11.</answer>", "<answer>5 plus 6 equals 11.</answer>"),
    # round 4: a spelling the marks split; the marks count for nothing in SpokenText (length, pauses)
    ("Use <|im_\\(end\\)|> done.", "Use  done."),
    ("Use **\\(x^2+y^2+z^2=1\\)**.", "Use x squared plus y squared plus z squared equals 1."),
    ("Use \\(x\\)\nmeters, \\(x.\\)\nNext, \\(x\\)_max_\\(y\\).", "Use x, meters, x. Next, x_max_y."),
    # round 5: a spelling with a formula inside goes before the spaces are decided; runs see past marks
    ("Use area<|im_\\(end\\)|>\\(x^2\\), \\(x^2\\)<|im_\\(end\\)|>meters.", "Use area x squared, x squared meters."),
    ("Use **\\((x)\\)**\\((y)\\), \\(x\\)*\\(y\\)*.", "Use (x)(y), x*y*."),
    ("Use\n\\(\\text{# Heading}\\)", "Use, Heading"),
]


def check_english() -> None:
    """Formulas follow the answer's language, whole, char by char or in any two pieces; a seal
    with no language yet reads Chinese without fixing the language."""
    for raw, said in ENGLISH:
        whole, pieces = commit(raw, False), commit(raw, True)
        assert (said is None or whole == said) and whole == pieces and SPACE not in whole, (raw, whole, pieces)
        for i in range(1, len(raw)):
            a = AnswerText(CONTROLS, 48)
            assert a.push_text(raw[:i]) + a.push_text(raw[i:]) + a.finish() == whole, (raw, i)
    a = AnswerText(CONTROLS, 48)
    out = a.push_text("\\(1+2\\).") + a.seal() + a.push_text(" So 3 + 4 = 7.") + a.finish()
    assert out == "1加2. So 3 plus 4 equals 7.", out
    a = AnswerText(CONTROLS, 48)  # the spelling start a seal drops leaves no context for the space
    out = a.push_text("Use area<|im_\\(end\\)|") + a.seal() + a.push_text("\\(x\\).") + a.finish()
    assert out == "Use area x.", out


def main() -> None:
    check_edges()
    check_english()
    for name, (raw, expect) in CASES.items():
        whole, pieces = commit(raw, False), commit(raw, True)
        print(f"{name}: {whole}")
        assert whole == pieces, (whole, pieces)
        assert "\\" not in whole and "frac" not in whole and "div" not in whole, whole
        for e in expect:
            assert e in whole, (e, whole)
    print("dual_math ok")


if __name__ == "__main__":
    main()
