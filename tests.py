import sys

# Force UTF-8 output on Windows consoles that default to cp1252
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# Verify correct virtual environment is active
try:
    import nltk
    import flask
    import groq
except ImportError as e:
    print("=" * 60)
    print("ERROR: Wrong virtual environment is active!")
    print(f"Missing module: {e}")
    print()
    print("Please run these commands:")
    print(r"  cd 'c:\git_projects\LLM AGENT ASSISTED CHAT MESSENGER\llm_chat_messenger'")
    print(r"  .\venv\Scripts\activate")
    print(r"  pip install -r requirements.txt")
    print(r"  python tests.py")
    print("=" * 60)
    sys.exit(1)

from preprocessing import MessagePreprocessor
from context_window import ContextWindowBuilder
from llm_processor import LLMProcessor
from config import MAX_HISTORY_LENGTH, GROQ_API_KEY, FIREWORKS_API_KEY


passed = 0
failed = 0
failed_names = []


def run(name, fn):
    global passed, failed
    try:
        fn()
        print(f"✅ {name} PASSED")
        passed += 1
    except AssertionError as e:
        print(f"❌ {name} FAILED: {e}")
        failed += 1
        failed_names.append(name)
    except Exception as e:
        print(f"❌ {name} FAILED: unexpected error: {e}")
        failed += 1
        failed_names.append(name)


# ============================================================
# PREPROCESSING MODULE TESTS
# ============================================================
print("\n=== PREPROCESSING MODULE TESTS ===")
pre = MessagePreprocessor()


def test_p1():
    out = pre.process("Hello, how are you doing today?")
    assert isinstance(out, str) and len(out) > 0, "expected non-empty string"
    print(f"  result: {out!r}")

def test_p2():
    out = pre.process("Heyyyy!!! That is sooooo cooool")
    assert "yyy" not in out, f"repeated y not reduced: {out!r}"
    assert "ooo" not in out, f"repeated o not reduced: {out!r}"

def test_p3():
    out = pre.process("I am going to the store")
    lower = out.lower().split()
    for sw in ("am", "to", "the"):
        assert sw not in lower, f"stop word {sw!r} not removed: {out!r}"
    assert "store" in out, f"content word missing: {out!r}"

def test_p4():
    out = pre.process("Hello @world #python 😊 test")
    assert "@" not in out
    assert "#" not in out
    assert "😊" not in out
    assert "test" in out

def test_p5():
    out = pre.process("")
    assert out is not None and isinstance(out, str)

def test_p6():
    out = pre.process("I am the a an")
    assert out.strip() == "", f"expected empty, got {out!r}"

def test_p7():
    out = pre.process("@@@ ### !!!")
    assert isinstance(out, str)

def test_p8():
    out = pre.process("word " * 500)
    assert isinstance(out, str)

def test_p9():
    out = pre.process("Hello привет bonjour")
    assert isinstance(out, str)

def test_p10():
    out = pre.process("Call me at 12:30, please!")
    assert ("12" in out or "30" in out)
    assert ("!" in out or "," in out or "please" in out)


run("TEST P1", test_p1)
run("TEST P2", test_p2)
run("TEST P3", test_p3)
run("TEST P4", test_p4)
run("TEST P5", test_p5)
run("TEST P6", test_p6)
run("TEST P7", test_p7)
run("TEST P8", test_p8)
run("TEST P9", test_p9)
run("TEST P10", test_p10)


# ============================================================
# CONTEXT WINDOW TESTS
# ============================================================
print("\n=== CONTEXT WINDOW TESTS ===")


def test_c1():
    b = ContextWindowBuilder()
    b.add_message("User A", "Hello")
    ctx = b.build_context("hello")
    assert len(ctx) == 2
    assert ctx[-1]["sender"] == "current"
    assert ctx[-1]["message"] == "hello"

def test_c2():
    b = ContextWindowBuilder()
    for i in range(MAX_HISTORY_LENGTH + 5):
        b.add_message("User A", f"message {i}")
    ctx = b.build_context("final")
    assert len(ctx) == MAX_HISTORY_LENGTH + 1, f"got {len(ctx)}"

def test_c3():
    b = ContextWindowBuilder()
    b.add_message("User A", "FIRST MESSAGE")
    for i in range(MAX_HISTORY_LENGTH):
        b.add_message("User B", f"message {i}")
    ctx = b.build_context("test")
    messages = [e["message"] for e in ctx]
    assert "FIRST MESSAGE" not in messages

def test_c4():
    b = ContextWindowBuilder()
    b.add_message("User A", "first")
    b.add_message("User B", "second")
    b.add_message("User A", "third")
    ctx = b.build_context("current")
    assert ctx[0]["message"] == "first"
    assert ctx[1]["message"] == "second"
    assert ctx[2]["message"] == "third"
    assert ctx[3]["sender"] == "current"

def test_c5():
    b = ContextWindowBuilder()
    ctx = b.build_context("only message")
    assert len(ctx) == 1
    assert ctx[0]["sender"] == "current"

def test_c6():
    b = ContextWindowBuilder()
    for i in range(5):
        b.add_message("User A", f"msg {i}")
    ctx = b.build_context("CURRENT")
    assert ctx[-1]["message"] == "CURRENT"
    assert ctx[-1]["sender"] == "current"

def test_c7():
    b = ContextWindowBuilder()
    b.add_message("User A", "hello")
    c1 = b.build_context("first current")
    c2 = b.build_context("second current")
    assert c1[-1]["message"] == "first current"
    assert c2[-1]["message"] == "second current"
    assert len(c1) == len(c2)

def test_c8():
    b = ContextWindowBuilder()
    b.add_message("User A", "hello")
    ctx = b.build_context("")
    assert ctx[-1]["message"] == ""
    assert ctx[-1]["sender"] == "current"

def test_c9():
    b = ContextWindowBuilder()
    long_msg = "word " * 300
    b.add_message("User A", long_msg)
    ctx = b.build_context(long_msg)
    assert isinstance(ctx, list)

def test_c10():
    b = ContextWindowBuilder()
    b.add_message("User A", "ping")
    b.add_message("User B", "pong")
    ctx = b.build_context("test")
    assert ctx[0]["sender"] == "User A"
    assert ctx[1]["sender"] == "User B"


run("TEST C1", test_c1)
run("TEST C2", test_c2)
run("TEST C3", test_c3)
run("TEST C4", test_c4)
run("TEST C5", test_c5)
run("TEST C6", test_c6)
run("TEST C7", test_c7)
run("TEST C8", test_c8)
run("TEST C9", test_c9)
run("TEST C10", test_c10)


# ============================================================
# LLM PROCESSOR TESTS
# ============================================================
print("\n=== LLM PROCESSOR TESTS ===")

has_any_key = bool(
    (GROQ_API_KEY and GROQ_API_KEY != "your_api_key_here")
    or FIREWORKS_API_KEY
)

if not has_any_key:
    print("⚠️  Skipping LLM tests — neither GROQ_API_KEY nor FIREWORKS_API_KEY is set")
else:
    processor = LLMProcessor()

    def test_l1():
        ctx = [{"sender": "current", "message": "what is a REST API?"}]
        r = processor.analyze(ctx)
        assert r["has_question"] == True, f"got {r}"
        assert len(r["question_answer"]) > 0

    def test_l2():
        ctx = [{"sender": "current", "message": "explain JWT authentication"}]
        r = processor.analyze(ctx)
        assert r["has_complex_content"] == True, f"got {r}"

    def test_l3():
        ctx = [{"sender": "current", "message": "ok thanks"}]
        r = processor.analyze(ctx)
        assert r["has_question"] == False, f"got {r}"
        assert r["has_complex_content"] == False, f"got {r}"

    def test_l4():
        ctx = [{"sender": "current", "message": "what does API mean and how does OAuth work?"}]
        r = processor.analyze(ctx)
        assert r["has_question"] == True, f"got {r}"
        assert r["has_complex_content"] == True, f"got {r}"

    def test_l5():
        ctx = [{"sender": "current", "message": "hello"}]
        r = processor.analyze(ctx)
        for k in ("has_question", "question_answer", "has_complex_content", "complex_content_answer"):
            assert k in r, f"missing key {k}"

    def test_l6():
        p = LLMProcessor()
        p._groq_client = None
        ctx = [{"sender": "current", "message": "what is Python?"}]
        r = p.analyze(ctx)
        assert r is not None
        assert "has_question" in r

    def test_l7():
        p = LLMProcessor()
        p._groq_client = None
        p._fireworks_api_key = "invalid_key"
        ctx = [{"sender": "current", "message": "test"}]
        r = p.analyze(ctx)
        assert r["has_question"] == False
        assert r["has_complex_content"] == False
        assert r["question_answer"] == ""

    def test_l8():
        ctx = [{"sender": "current", "message": ""}]
        r = processor.analyze(ctx)
        assert isinstance(r, dict)

    def test_l9():
        ctx = []
        for i in range(10):
            ctx.append({"sender": "User A", "message": f"message number {i}"})
        ctx.append({"sender": "current", "message": "what does LLM stand for?"})
        r = processor.analyze(ctx)
        assert r["has_question"] == True or r["has_complex_content"] == True

    def test_l10():
        ctx = [{"sender": "current", "message": "что такое API?"}]
        r = processor.analyze(ctx)
        assert r["has_question"] == True or r["has_complex_content"] == True
        print(f"  Russian annotation: q={r['question_answer']!r} c={r['complex_content_answer']!r}")

    run("TEST L1", test_l1)
    run("TEST L2", test_l2)
    run("TEST L3", test_l3)
    run("TEST L4", test_l4)
    run("TEST L5", test_l5)
    run("TEST L6", test_l6)
    run("TEST L7", test_l7)
    run("TEST L8", test_l8)
    run("TEST L9", test_l9)
    run("TEST L10", test_l10)


# ============================================================
# FINAL SUMMARY
# ============================================================
total = passed + failed
print("\n==========================================")
print(f"RESULTS: {passed} passed, {failed} failed out of {total} total")
print("==========================================")
if failed_names:
    print("Failed tests:")
    for n in failed_names:
        print(f"  - {n}")
