"""AI Study & Knowledge Assistant - Gradio app.   Run:  python app.py"""
import logging
import os

import gradio as gr

from rag_core import (
    Assistant, InvalidDocument, KnowledgeBase, format_answer, generate_practice_questions,
    llm_enabled, summarize_document,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
HERE = os.path.dirname(os.path.abspath(__file__))
ALL = "All documents"

KB = KnowledgeBase()
for problem in KB.load_folder(os.path.join(HERE, "sample_docs")):
    logging.warning(problem)


def choices():
    return [ALL] + KB.names()


def doc_rows():
    return [[d.name, len(d.pages), d.word_count, len(d.flagged)] for d in KB.docs.values()]


def flagged_text():
    lines = [f"**{d.name}**: removed `{f}`" for d in KB.docs.values() for f in d.flagged]
    return "\n\n".join(lines) or "No instruction-like text was removed."


def mode_label():
    return f"Mode: **{'LLM (' + os.getenv('LLM_PROVIDER') + ')' if llm_enabled() else 'extractive (offline, no API key)'}**"


# ---------------- chat ----------------
def chat(message, history, doc_choice, session):
    history = history or []
    session = session or Assistant(KB)
    if not (message or "").strip():
        return history, "", session, gr.update()
    try:
        ans = session.ask(message, None if doc_choice == ALL else doc_choice)
        reply, stats = format_answer(ans), f"Last response: {ans.latency:.3f}s (retrieval {ans.retrieval_s:.3f}s, generation {ans.generation_s:.3f}s)"
    except Exception as exc:  # never crash the UI
        logging.exception("chat failed")
        reply, stats = f"Something went wrong ({type(exc).__name__}). Please try again.", "Error"
    history = history + [{"role": "user", "content": message}, {"role": "assistant", "content": reply}]
    return history, "", session, stats


def clear_chat():
    return [], Assistant(KB), "Chat cleared."


# ---------------- summary / questions ----------------
def do_summary(doc, n):
    if not doc or doc == ALL:
        return "Pick one document to summarise."
    try:
        return summarize_document(KB, doc, int(n))
    except Exception as exc:
        logging.exception("summary failed")
        return f"Could not summarise ({type(exc).__name__})."


def do_questions(doc):
    try:
        return generate_practice_questions(KB, None if doc in (None, ALL) else doc, 5)
    except Exception as exc:
        logging.exception("questions failed")
        return f"Could not generate questions ({type(exc).__name__})."


# ---------------- upload ----------------
def do_upload(files):
    msgs = []
    for f in files or []:
        path = f if isinstance(f, str) else getattr(f, "name", str(f))
        try:
            d = KB.add_path(path)
            msgs.append(f"Loaded **{d.name}** ({len(d.pages)} pages).")
        except InvalidDocument as exc:
            msgs.append(f"Skipped: {exc}")
        except Exception as exc:
            logging.exception("upload failed")
            msgs.append(f"Skipped {os.path.basename(path)}: unexpected error ({type(exc).__name__}).")
    if not files:
        msgs.append("No file selected.")
    upd = gr.update(choices=choices())
    return "\n\n".join(msgs), doc_rows(), flagged_text(), upd, upd, upd


with gr.Blocks(title="AI Study & Knowledge Assistant") as demo:
    gr.Markdown("# AI Study & Knowledge Assistant\nAsk questions about your course notes. Answers cite the document and page.")
    gr.Markdown(mode_label())
    session = gr.State(None)

    with gr.Tab("Chat"):
        doc_pick = gr.Dropdown(choices(), value=ALL, label="Search in")
        bot = gr.Chatbot(type="messages", height=420, label="Assistant")
        stats = gr.Markdown("")
        with gr.Row():
            box = gr.Textbox(placeholder="e.g. How is recall defined?", show_label=False, scale=5)
            send = gr.Button("Ask", variant="primary", scale=1)
        clear = gr.Button("Clear chat")
        gr.Examples(
            ["What are the three main types of machine learning?", "Why do LLMs hallucinate, and how does RAG reduce it?",
             "What is the capital of Australia?"], inputs=box)
        for trigger in (send.click, box.submit):
            trigger(chat, [box, bot, doc_pick, session], [bot, box, session, stats])
        clear.click(clear_chat, None, [bot, session, stats])

    with gr.Tab("Summary"):
        sum_doc = gr.Dropdown(KB.names(), value=KB.names()[0] if KB.names() else None, label="Document")
        sum_n = gr.Slider(3, 10, value=6, step=1, label="Sentences (extractive mode)")
        sum_btn = gr.Button("Summarise", variant="primary")
        sum_out = gr.Markdown()
        sum_btn.click(do_summary, [sum_doc, sum_n], sum_out)

    with gr.Tab("Practice questions"):
        q_doc = gr.Dropdown(choices(), value=ALL, label="Material")
        q_btn = gr.Button("Generate 5 practice questions", variant="primary")
        q_out = gr.Markdown()
        q_btn.click(do_questions, q_doc, q_out)

    with gr.Tab("Documents"):
        up = gr.File(label="Upload .txt, .md or .pdf", file_count="multiple", file_types=[".txt", ".md", ".pdf"], type="filepath")
        up_btn = gr.Button("Add to knowledge base", variant="primary")
        up_msg = gr.Markdown()
        table = gr.Dataframe(value=doc_rows(), headers=["Document", "Pages", "Words", "Suspicious lines removed"], interactive=False)
        gr.Markdown("### Safety screen")
        flagged = gr.Markdown(flagged_text())
        up_btn.click(do_upload, up, [up_msg, table, flagged, doc_pick, q_doc, sum_doc])

if __name__ == "__main__":
    demo.launch()
