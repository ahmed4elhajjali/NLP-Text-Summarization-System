"""
NLP Text Summarization System
Streamlit app — run: streamlit run app.py
"""

import streamlit as st
import os
import time
from dotenv import load_dotenv

load_dotenv()

from src.summarizer import Summarizer
from src.preprocessor import Preprocessor
from src.evaluator import Evaluator
from utils.file_handler import extract_text_from_file
from utils.visualizer import (
    plot_length_comparison,
    plot_keyword_frequency,
    plot_compression_gauge,
    plot_rouge_scores,
)

st.set_page_config(
    page_title="NLP Text Summarizer",
    page_icon="📝",
    layout="wide",
)

st.markdown("""
<style>
.title-box{background:linear-gradient(135deg,#1e293b,#0f172a);
  border-radius:14px;padding:24px 30px;margin-bottom:24px;border:1px solid #334155}
.title-text{font-size:28px;font-weight:700;color:#f1f5f9;margin-bottom:4px}
.sub-text{font-size:14px;color:#64748b}
.method-card{background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;
  padding:14px 16px;margin-bottom:10px}
.method-title{font-size:13px;font-weight:600;color:#1e293b;margin-bottom:4px}
.method-desc{font-size:12px;color:#64748b;line-height:1.5}
.metric-box{background:#fff;border:1px solid #e2e8f0;border-radius:10px;
  padding:14px;text-align:center}
.metric-val{font-size:26px;font-weight:700;color:#6366f1}
.metric-lbl{font-size:11px;color:#64748b;margin-top:3px;text-transform:uppercase}
.summary-box{background:#f0fdf4;border:1px solid #86efac;border-radius:12px;
  padding:18px 20px;font-size:14px;line-height:1.8;color:#1e293b}
.original-box{background:#f8fafc;border:1px solid #e2e8f0;border-radius:12px;
  padding:18px 20px;font-size:13px;line-height:1.7;color:#374151}
.tag{display:inline-block;background:#ede9fe;color:#5b21b6;border-radius:8px;
  padding:3px 10px;font-size:11px;font-weight:600;margin:2px}
.step{display:flex;gap:12px;align-items:flex-start;margin-bottom:14px}
.step-num{background:#6366f1;color:#fff;border-radius:50%;width:24px;height:24px;
  display:flex;align-items:center;justify-content:center;font-size:12px;
  font-weight:700;flex-shrink:0;margin-top:1px}
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
for k, v in {
    "summary": None, "original": None, "metrics": None,
    "keywords": None, "method": None,
}.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="title-box">
  <div class="title-text">📝 NLP Text Summarization System</div>
  <div class="sub-text">
    Extractive · Abstractive · Hybrid methods &nbsp;·&nbsp;
    ROUGE evaluation &nbsp;·&nbsp; Arabic & English support
  </div>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")

    # API key for abstractive
    api_key = st.text_input(
        "Groq / OpenAI API Key",
        type="password",
        value=os.getenv("GROQ_API_KEY", os.getenv("OPENAI_API_KEY", "")),
        help="Required for Abstractive and Hybrid methods",
    )
    if api_key:
        if api_key.startswith("gsk_"):
            os.environ["GROQ_API_KEY"] = api_key
        else:
            os.environ["OPENAI_API_KEY"] = api_key

    st.divider()
    st.markdown("## 🔧 Summarization Method")

    method = st.radio(
        "Choose method:",
        ["Extractive (TF-IDF)", "Extractive (TextRank)",
         "Abstractive (LLM)", "Hybrid"],
        captions=[
            "No API key needed — picks best sentences",
            "No API key needed — graph-based ranking",
            "Requires API key — generates new text",
            "Extractive + Abstractive combined",
        ],
    )

    st.divider()
    st.markdown("## 📐 Parameters")
    summary_ratio = st.slider("Summary length (%)", 10, 50, 25,
                               help="Target length as % of original")
    language = st.selectbox("Language", ["Auto-detect", "English", "Arabic"])
    remove_stopwords = st.checkbox("Remove stopwords", value=True)
    show_keywords = st.checkbox("Show keywords", value=True)

    st.divider()
    st.markdown("## ℹ️ Methods Guide")
    for m_info in [
        ("TF-IDF", "Scores sentences by term frequency importance"),
        ("TextRank", "Like PageRank but for sentences"),
        ("Abstractive", "LLM generates a fresh summary"),
        ("Hybrid", "Extract key sentences → LLM refines"),
    ]:
        st.markdown(f"""
        <div class="method-card">
          <div class="method-title">{m_info[0]}</div>
          <div class="method-desc">{m_info[1]}</div>
        </div>""", unsafe_allow_html=True)

# ── Main tabs ─────────────────────────────────────────────────────────────────
tab_input, tab_result, tab_eval, tab_compare = st.tabs(
    ["📥 Input", "📄 Summary", "📊 Evaluation", "⚖️ Compare Methods"]
)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — INPUT
# ══════════════════════════════════════════════════════════════════════════════
with tab_input:
    col_text, col_file = st.columns([3, 2])

    with col_text:
        st.markdown("### ✍️ Enter or paste text")
        text_input = st.text_area(
            "Text to summarize",
            height=320,
            placeholder="Paste your article, document, or any text here...",
            label_visibility="collapsed",
        )

    with col_file:
        st.markdown("### 📂 Or upload a file")
        uploaded = st.file_uploader(
            "PDF, TXT, DOCX",
            type=["pdf", "txt", "docx"],
            label_visibility="collapsed",
        )
        if uploaded:
            with st.spinner("Extracting text..."):
                extracted = extract_text_from_file(uploaded)
            if extracted:
                text_input = extracted
                st.success(f"✅ Extracted {len(extracted.split())} words")
                with st.expander("Preview extracted text"):
                    st.text(extracted[:800] + ("..." if len(extracted) > 800 else ""))

        st.divider()
        st.markdown("### 💡 Try a sample")
        samples = {
            "AI Article (EN)": """Artificial intelligence (AI) is transforming industries at an unprecedented pace. Machine learning algorithms now power everything from recommendation systems to autonomous vehicles. Deep learning, a subset of machine learning, uses neural networks with many layers to learn complex patterns from large datasets. Natural language processing enables computers to understand and generate human language, leading to breakthroughs in translation, summarization, and conversational AI. Computer vision allows machines to interpret visual information, enabling applications in medical imaging, security, and autonomous systems. The rapid advancement of AI raises important questions about ethics, bias, privacy, and the future of work. Researchers and policymakers are working together to ensure AI development benefits all of humanity. Despite concerns, AI also offers enormous potential to solve some of humanity's greatest challenges, including climate change, disease, and poverty.""",
            "عربي — مقال تقني": """الذكاء الاصطناعي هو أحد أسرع المجالات نمواً في عالم التكنولوجيا الحديثة. يعتمد الذكاء الاصطناعي على خوارزميات التعلم الآلي التي تمكن الحواسيب من التعلم من البيانات واتخاذ القرارات دون برمجة صريحة. يستخدم التعلم العميق الشبكات العصبية الاصطناعية لمحاكاة عمل الدماغ البشري في معالجة المعلومات. أصبح معالجة اللغات الطبيعية ركيزة أساسية في تطبيقات الذكاء الاصطناعي، إذ يمكّن الآلات من فهم اللغة البشرية والتفاعل معها. تشمل تطبيقات الذكاء الاصطناعي مجالات الطب والتعليم والمواصلات والترفيه. يطرح هذا التقدم السريع تساؤلات مهمة حول الأخلاقيات والخصوصية ومستقبل سوق العمل.""",
        }
        chosen = st.selectbox("Sample text:", ["— select —"] + list(samples.keys()))
        if chosen != "— select —":
            text_input = samples[chosen]
            st.text_area("Preview:", value=text_input[:300] + "...", height=100,
                         disabled=True, label_visibility="collapsed")

    st.divider()

    # Stats row
    if text_input and text_input.strip():
        words  = len(text_input.split())
        sents  = text_input.count(".") + text_input.count("!") + text_input.count("?")
        chars  = len(text_input)
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Words",     f"{words:,}")
        c2.metric("Sentences", f"{max(sents,1):,}")
        c3.metric("Characters",f"{chars:,}")
        c4.metric("Method",    method.split("(")[1].rstrip(")") if "(" in method else method[:8])

    # Summarize button
    st.divider()
    col_btn, col_tip = st.columns([2, 3])
    with col_btn:
        run_btn = st.button("🚀 Summarize Now", type="primary",
                            use_container_width=True,
                            disabled=not (text_input and text_input.strip()))
    with col_tip:
        if not (text_input and text_input.strip()):
            st.info("👆 Paste text or upload a file to get started")

    if run_btn and text_input and text_input.strip():
        preprocessor = Preprocessor(remove_stopwords=remove_stopwords)
        summarizer   = Summarizer()
        evaluator    = Evaluator()

        with st.spinner("Processing..."):
            # Preprocess
            clean_text = preprocessor.clean(text_input)
            sentences  = preprocessor.tokenize_sentences(text_input)
            keywords   = preprocessor.extract_keywords(clean_text, top_n=15)

            # Summarize
            n_sentences = max(1, int(len(sentences) * summary_ratio / 100))

            t0 = time.time()
            if "TF-IDF" in method:
                summary = summarizer.tfidf_summarize(sentences, clean_text, n_sentences)
            elif "TextRank" in method:
                summary = summarizer.textrank_summarize(sentences, n_sentences)
            elif "Abstractive" in method:
                summary = summarizer.abstractive_summarize(text_input, summary_ratio, language)
            elif "Hybrid" in method:
                summary = summarizer.hybrid_summarize(sentences, clean_text, text_input,
                                                       n_sentences, language)
            elapsed = time.time() - t0

            # Evaluate
            metrics = evaluator.evaluate(text_input, summary)
            metrics["time"] = round(elapsed, 2)
            metrics["compression"] = round(
                (1 - len(summary.split()) / max(len(text_input.split()), 1)) * 100, 1
            )

            # Store in session
            st.session_state.summary  = summary
            st.session_state.original = text_input
            st.session_state.metrics  = metrics
            st.session_state.keywords = keywords
            st.session_state.method   = method

        st.success("✅ Done! Check the Summary tab.")
        st.balloons()


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — SUMMARY RESULT
# ══════════════════════════════════════════════════════════════════════════════
with tab_result:
    if not st.session_state.summary:
        st.info("👈 Go to Input tab, paste your text, and click Summarize.")
        st.stop()

    summary  = st.session_state.summary
    original = st.session_state.original
    metrics  = st.session_state.metrics
    keywords = st.session_state.keywords

    # Metrics row
    m1,m2,m3,m4 = st.columns(4)
    m1.markdown(f'<div class="metric-box"><div class="metric-val">{metrics["compression"]}%</div><div class="metric-lbl">Compression</div></div>', unsafe_allow_html=True)
    m2.markdown(f'<div class="metric-box"><div class="metric-val">{len(summary.split()):,}</div><div class="metric-lbl">Summary Words</div></div>', unsafe_allow_html=True)
    m3.markdown(f'<div class="metric-box"><div class="metric-val">{metrics["time"]}s</div><div class="metric-lbl">Processing Time</div></div>', unsafe_allow_html=True)
    m4.markdown(f'<div class="metric-box"><div class="metric-val">{metrics.get("rouge1",0):.2f}</div><div class="metric-lbl">ROUGE-1</div></div>', unsafe_allow_html=True)

    st.markdown("---")

    col_sum, col_orig = st.columns([3, 2])

    with col_sum:
        st.markdown("### 📄 Summary")
        st.markdown(f'<div class="summary-box">{summary}</div>', unsafe_allow_html=True)

        # Keywords
        if show_keywords and keywords:
            st.markdown("#### 🏷️ Key Terms")
            tags_html = "".join(f'<span class="tag">{k}</span>' for k, _ in keywords[:12])
            st.markdown(tags_html, unsafe_allow_html=True)

        # Download
        st.markdown("---")
        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            st.download_button("⬇️ Download Summary (.txt)",
                               data=summary.encode("utf-8"),
                               file_name="summary.txt", mime="text/plain",
                               use_container_width=True)
        with col_dl2:
            full_report = f"=== NLP SUMMARIZATION REPORT ===\n\nMETHOD: {st.session_state.method}\n\nMETRICS:\n- Compression: {metrics['compression']}%\n- Words: {len(summary.split())}\n- ROUGE-1: {metrics.get('rouge1',0):.3f}\n- ROUGE-2: {metrics.get('rouge2',0):.3f}\n- Time: {metrics['time']}s\n\nKEYWORDS:\n{', '.join(k for k,_ in (keywords or []))}\n\nSUMMARY:\n{summary}\n\nORIGINAL:\n{original}"
            st.download_button("⬇️ Download Full Report (.txt)",
                               data=full_report.encode("utf-8"),
                               file_name="summary_report.txt", mime="text/plain",
                               use_container_width=True)

    with col_orig:
        st.markdown("### 📃 Original Text")
        st.markdown(f'<div class="original-box" style="max-height:420px;overflow-y:auto">{original[:2000]}{"..." if len(original)>2000 else ""}</div>', unsafe_allow_html=True)

        # Length comparison chart
        st.markdown("#### 📊 Length Comparison")
        fig_len = plot_length_comparison(len(original.split()), len(summary.split()))
        st.plotly_chart(fig_len, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — EVALUATION
# ══════════════════════════════════════════════════════════════════════════════
with tab_eval:
    if not st.session_state.metrics:
        st.info("👈 Summarize a text first to see evaluation metrics.")
        st.stop()

    metrics  = st.session_state.metrics
    keywords = st.session_state.keywords

    st.markdown("### 📊 Evaluation Metrics")

    col_a, col_b = st.columns(2)

    with col_a:
        # ROUGE scores chart
        fig_rouge = plot_rouge_scores(
            metrics.get("rouge1", 0),
            metrics.get("rouge2", 0),
            metrics.get("rougeL", 0),
        )
        st.plotly_chart(fig_rouge, use_container_width=True)

    with col_b:
        # Compression gauge
        fig_gauge = plot_compression_gauge(metrics["compression"])
        st.plotly_chart(fig_gauge, use_container_width=True)

    # Keyword frequency chart
    if keywords:
        st.markdown("### 🏷️ Keyword Frequency")
        fig_kw = plot_keyword_frequency(keywords[:15])
        st.plotly_chart(fig_kw, use_container_width=True)

    # Metrics table
    st.markdown("### 📋 Detailed Scores")
    import pandas as pd
    metric_data = {
        "Metric": ["ROUGE-1 (F1)", "ROUGE-2 (F1)", "ROUGE-L (F1)",
                   "Compression Rate", "Processing Time", "Summary Words"],
        "Value":  [f"{metrics.get('rouge1',0):.4f}",
                   f"{metrics.get('rouge2',0):.4f}",
                   f"{metrics.get('rougeL',0):.4f}",
                   f"{metrics['compression']}%",
                   f"{metrics['time']} sec",
                   str(len(st.session_state.summary.split()))],
        "Interpretation": [
            "Unigram overlap — higher is better",
            "Bigram overlap — higher is better",
            "Longest common subsequence",
            "How much shorter the summary is",
            "Total generation time",
            "Words in generated summary",
        ],
    }
    st.dataframe(pd.DataFrame(metric_data), use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — COMPARE METHODS
# ══════════════════════════════════════════════════════════════════════════════
with tab_compare:
    st.markdown("### ⚖️ Compare All Methods Side by Side")

    if not st.session_state.original:
        st.info("👈 Summarize a text first, then come here to compare methods.")
        st.stop()

    if st.button("🔄 Run All Methods & Compare", type="primary", use_container_width=True):
        original    = st.session_state.original
        preprocessor = Preprocessor(remove_stopwords=True)
        summarizer   = Summarizer()
        evaluator    = Evaluator()

        clean_text = preprocessor.clean(original)
        sentences  = preprocessor.tokenize_sentences(original)
        n_sents    = max(2, int(len(sentences) * 0.25))

        results = {}
        methods_to_run = [
            ("TF-IDF",     lambda: summarizer.tfidf_summarize(sentences, clean_text, n_sents)),
            ("TextRank",   lambda: summarizer.textrank_summarize(sentences, n_sents)),
        ]
        has_key = os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY")
        if has_key:
            methods_to_run += [
                ("Abstractive", lambda: summarizer.abstractive_summarize(original, 25, "Auto-detect")),
                ("Hybrid",      lambda: summarizer.hybrid_summarize(sentences, clean_text, original, n_sents, "Auto-detect")),
            ]

        prog = st.progress(0, text="Running methods...")
        for i, (name, fn) in enumerate(methods_to_run):
            with st.spinner(f"Running {name}..."):
                t0 = time.time()
                summ = fn()
                elapsed = round(time.time() - t0, 2)
                m = evaluator.evaluate(original, summ)
                m["time"] = elapsed
                m["words"] = len(summ.split())
                m["compression"] = round((1 - m["words"] / max(len(original.split()), 1)) * 100, 1)
                results[name] = {"summary": summ, "metrics": m}
            prog.progress((i + 1) / len(methods_to_run), text=f"Done: {name}")

        prog.empty()
        st.success("✅ All methods complete!")

        # Show comparison table
        import pandas as pd
        rows = []
        for name, res in results.items():
            m = res["metrics"]
            rows.append({
                "Method":      name,
                "ROUGE-1":     round(m.get("rouge1", 0), 3),
                "ROUGE-2":     round(m.get("rouge2", 0), 3),
                "ROUGE-L":     round(m.get("rougeL", 0), 3),
                "Words":       m["words"],
                "Compression": f"{m['compression']}%",
                "Time (s)":    m["time"],
            })
        df_cmp = pd.DataFrame(rows)
        st.dataframe(df_cmp, use_container_width=True, hide_index=True)

        # Show summaries
        st.markdown("---")
        cols = st.columns(len(results))
        for col, (name, res) in zip(cols, results.items()):
            with col:
                st.markdown(f"**{name}**")
                st.markdown(f'<div class="summary-box" style="font-size:12px;min-height:180px">{res["summary"]}</div>', unsafe_allow_html=True)
                m = res["metrics"]
                st.caption(f"ROUGE-1: {m.get('rouge1',0):.3f} · {m['words']} words · {m['time']}s")

        if not has_key:
            st.info("💡 Add a Groq/OpenAI API key in the sidebar to also compare Abstractive and Hybrid methods.")
