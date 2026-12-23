"""Local TinyStories playground. Run with python -m streamlit run app.py."""
import streamlit as st

from generate import CHECKPOINTS, TOKENIZER, Stats, checkpoints, format_stats, load_engine, stream_generate

st.set_page_config(page_title="Storybook · Mini LLM", page_icon="📖", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 72rem; padding-top: 3.8rem;}
.eyebrow {color: #74e1c0; font-size: .74rem; font-weight: 650; letter-spacing: .16em;}
h1 {letter-spacing: -.04em; padding-top: .25rem !important;}
[data-testid="stChatMessage"] {padding: 1rem; border-radius: 16px; margin-bottom: .35rem;}
[data-testid="stChatMessage"] p {line-height: 1.7;}
[data-testid="stSidebar"] {border-right: 1px solid #2a3037;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(max_entries=2, show_spinner="Loading local weights…")
def cached_engine(path, revision):
    # Revision changes when training replaces the selected snapshot.
    return load_engine(path)


st.markdown('<div class="eyebrow">MINI LLM &nbsp; / &nbsp; LOCAL PLAYGROUND</div>',
            unsafe_allow_html=True)
st.title("Storybook")
st.caption("Each prompt starts fresh. Chat mode adds the same role labels used during fine-tuning.")

def open_checkpoint(path):
    revision = tuple(p.stat().st_mtime_ns for p in
                     (path / "train_state.json", path / "model.safetensors", TOKENIZER))
    return cached_engine(str(path), revision)


families = {"29M": CHECKPOINTS, "50M": CHECKPOINTS.parent / "checkpoints_50m"}
family = st.sidebar.radio("Model size", list(families), horizontal=True)
available = checkpoints(families[family])
if not available:
    st.info(f"No trained {family} weights yet. Expected snapshots in {families[family].name}/.")
    st.stop()

with st.sidebar:
    st.subheader("Story settings")
    by_name = {d.name: d for d in available}
    can_compare = {"best", "sft_best"} <= by_name.keys()
    compare = st.checkbox("Compare best and sft_best", disabled=not can_compare,
                          help="Run both checkpoints on the same input, one after the other.")
    try:
        if compare:
            runs = [(open_checkpoint(by_name["best"]), False),
                    (open_checkpoint(by_name["sft_best"]), True)]
            engine, chat = runs[1]
            st.caption("Left · Base Completion   /   Right · Chat Mode")
        else:
            path = st.selectbox("Checkpoint", available, format_func=lambda d: d.name)
            engine = open_checkpoint(path)
            chat = st.toggle("Chat Mode", value=engine.mode == "chat", key=f"mode_{family}_{path.name}")
            st.caption("Chat Mode" if chat else "Base Completion")
            runs = [(engine, chat)]
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        st.error(f"Could not open this checkpoint. {exc}")
        st.stop()
    context = engine.model.cfg.max_seq_len
    st.caption(f"Step {engine.step:,} · {engine.dtype} · {context} context tokens")
    max_new = st.slider("Max new tokens", 1, context - 1, min(200, context - 1))
    temp = st.slider("Temperature", 0.0, 2.0, 0.8, 0.05, help="Zero picks the most likely token.")
    k = st.number_input("Top K", 0, engine.model.cfg.vocab_size, 40,
                        help="Zero disables this filter.")
    p = st.slider("Top P", 0.01, 1.0, 0.9, 0.01, help="One disables nucleus filtering.")
    penalty = st.slider("Repetition penalty", 1.0, 2.0, 1.1, 0.05)
    seed = st.number_input("Seed", 0, 4294967295, 42) if st.checkbox("Use a fixed seed") else None
    st.divider()
    if st.button("Clear", use_container_width=True):
        st.session_state.messages = []

messages = st.session_state.setdefault("messages", [])
starter = None
if not messages:
    st.divider()
    st.markdown("**Try an instruction**" if chat else "**Try a beginning**")
    examples = (("Write a story about a brave little dog who gets lost.",
                 "Write a short story using the words: moon, boat, happy", "Hi!")
                if chat else ("Once upon a time, a little fox found a golden key.",
                              "One rainy morning in Mysuru, a boy named Varun",
                              "The tiny robot looked up at the moon and said,"))
    for example in examples:
        if st.button(example, use_container_width=True):
            starter = example


def panels(n):
    return st.columns(n) if n > 1 else [st.container()]


for question, answers in messages:
    with st.chat_message("user"):
        st.markdown(question)
    for panel, (label, text, caption) in zip(panels(len(answers)), answers):
        with panel, st.chat_message("assistant"):
            st.caption(label)
            st.markdown(text)
            st.caption(caption)

typed = st.chat_input("Enter an instruction…" if chat else "Write the first line of a story…")
prompt = typed or starter
if prompt and prompt.strip():
    with st.chat_message("user"):
        st.markdown(prompt)
    answers = []
    for panel, (active, use_chat) in zip(panels(len(runs)), runs):
        with panel, st.chat_message("assistant"):
            mode = "Chat Mode" if use_chat else "Base Completion"
            label = f"{family} · {active.path.name} · {mode} · step {active.step:,}"
            st.caption(label)
            stats = Stats()
            try:
                result = st.write_stream(stream_generate(
                    active, prompt, chat=use_chat, max_new_tokens=max_new, temperature=temp,
                    top_k=int(k), top_p=p, repetition_penalty=penalty, seed=seed, stats=stats
                ))
            except (RuntimeError, ValueError) as exc:
                st.error(f"Generation stopped. {exc}")
                st.stop()
            if not result:
                result = "_No visible text generated. Try another prompt._"
                st.markdown(result)
            caption = format_stats(stats)
            st.caption(caption)
            answers.append((label, result, caption))
    messages.append((prompt, answers))
