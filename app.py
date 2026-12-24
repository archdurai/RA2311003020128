import streamlit as st
from dotenv import load_dotenv
from rag import analyze

load_dotenv()
st.set_page_config(page_title="CareerLens AI", page_icon="🎯", layout="wide")
st.title("🎯 CareerLens AI")
st.caption("Evidence-grounded resume analysis powered by Retrieval-Augmented Generation (RAG).")

with st.sidebar:
    st.subheader("How it works")
    st.markdown("1. Split resume into overlapping chunks.\n2. Embed and retrieve relevant evidence.\n3. Compare skills deterministically.\n4. Ask the LLM for grounded structured analysis.")
    st.info("Your text is sent to the configured OpenAI API for embeddings and analysis. Avoid entering information you do not want processed by that provider.")

left, right = st.columns(2)
with left:
    resume = st.text_area("Resume text", height=420, placeholder="Paste your resume text here...")
with right:
    jd = st.text_area("Job description", height=420, placeholder="Paste the target job description here...")

if st.button("Analyze job fit", type="primary", use_container_width=True):
    if not resume.strip() or not jd.strip():
        st.error("Please provide both resume text and a job description.")
    else:
        with st.spinner("Retrieving resume evidence and generating analysis..."):
            try:
                result = analyze(resume, jd)
                st.subheader("Assessment")
                st.write(result.get("overall_assessment", ""))
                st.caption(result.get("caveat", ""))

                a, b = st.columns(2)
                with a:
                    st.subheader("Strengths")
                    for item in result.get("strengths", []):
                        st.markdown(f"**{item.get('point', '')}**")
                        st.write(f"Evidence: {item.get('resume_evidence', '')}")
                with b:
                    st.subheader("Skill gaps")
                    for item in result.get("gaps", []):
                        st.markdown(f"**{item.get('requirement', '')}** — {item.get('status', '')}")
                        st.write(item.get("evidence", ""))

                st.subheader("Truthful improvement suggestions")
                for item in result.get("improvements", []):
                    st.markdown(f"- {item}")
                st.subheader("Interview preparation")
                for item in result.get("interview_focus", []):
                    st.markdown(f"- {item}")

                with st.expander("Retrieval and keyword diagnostics"):
                    st.metric("Keyword overlap signal (not an ATS score)", result["keyword_analysis"]["overlap_ratio"])
                    st.write("Matched terms:", ", ".join(result["keyword_analysis"]["matched_terms"]))
                    st.write("Potential gaps:", ", ".join(result["keyword_analysis"]["potential_gaps"]))
                    for item in result["retrieved_evidence"]:
                        st.markdown(f"**Chunk {item['index'] + 1} · similarity {item['score']:.3f}**")
                        st.write(item["chunk"])
                with st.expander("Raw structured LLM output"):
                    st.json({k: v for k, v in result.items() if k != "retrieved_evidence"})
            except Exception as exc:
                st.error(f"Analysis failed: {exc}")
