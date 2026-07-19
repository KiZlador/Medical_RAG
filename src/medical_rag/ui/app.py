import streamlit as st
import requests
import time

st.set_page_config(
    page_title="Medical RAG System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
.main {
    padding: 2rem;
}
.answer-box {
    background-color: #f0f8ff;
    color: #1a1a1a;
    padding: 1.5rem;
    border-radius: 0.5rem;
    border-left: 4px solid #1e88e5;
    margin: 1rem 0;
    font-size: 1.1rem;
    line-height: 1.6;
}
.answer-box p {
    color: #1a1a1a !important;
    margin: 0;
}
.routing-box {
    background-color: #f9f9f9;
    padding: 1rem;
    border-radius: 0.5rem;
    border: 1px solid #ddd;
    margin: 1rem 0;
}
.routing-box h4 {
    margin: 0 0 0.5rem 0;
    color: #333;
}
.routing-badge {
    display: inline-block;
    padding: 0.3rem 0.8rem;
    border-radius: 0.3rem;
    font-weight: bold;
    font-size: 0.85rem;
    margin-right: 0.5rem;
}
.routing-phi { background-color: #bbdefb; color: #0d47a1; }
.routing-meditron { background-color: #e1bee7; color: #4a148c; }
.routing-yandex { background-color: #ffe0b2; color: #bf360c; }
.metric-card {
    background-color: #f5f5f5;
    padding: 1rem;
    border-radius: 0.5rem;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

API_URL = "http://localhost:8000"

st.title("🏥 Medical RAG System")
st.markdown("Upload medical documents and ask questions. The system automatically selects the best AI model for your query.")

tab1, tab2 = st.tabs(["💬 Ask Question", "📄 Upload Document"])

with tab1:
    st.header("Ask a Medical Question")

    question = st.text_area(
        "Your question",
        placeholder="e.g., Is cancer curable?",
        height=100,
        label_visibility="collapsed",
    )

    if st.button("🔍 Ask Question", type="primary", use_container_width=True) and question:
        with st.spinner("🤔 Thinking..."):
            start_time = time.time()
            try:
                response = requests.post(
                    f"{API_URL}/query",
                    json={"question": question},
                    timeout=300,
                )
                elapsed_time = time.time() - start_time

                if response.status_code == 200:
                    result = response.json()

                    st.markdown("### 💡 Answer")
                    st.markdown(f'<div class="answer-box">{result["answer"]}</div>', unsafe_allow_html=True)

                    st.markdown("### 🎯 Why This Model?")
                    llm_response = result.get("llm_response", {})
                    provider = llm_response.get("provider", "unknown")
                    routing_classes = {
                        "local_primary": "routing-phi",
                        "local_medical": "routing-meditron",
                        "cloud_yandex": "routing-yandex",
                    }
                    provider_names = {
                        "local_primary": "Phi-3.5-mini",
                        "local_medical": "Meditron 7B",
                        "cloud_yandex": "YandexGPT",
                    }
                    provider_descriptions = {
                        "local_primary": "Fast, general-purpose model for simple questions",
                        "local_medical": "Medical domain specialist for healthcare questions",
                        "cloud_yandex": "Powerful cloud model for complex reasoning",
                    }

                    badge_class = routing_classes.get(provider, "routing-phi")
                    provider_name = provider_names.get(provider, provider)
                    provider_desc = provider_descriptions.get(provider, "")

                    st.markdown(
                        f'<div class="routing-box">'
                        f'<h4>🤖 Selected Model</h4>'
                        f'<span class="routing-badge {badge_class}">{provider_name}</span>'
                        f'<span style="color: #666; font-size: 0.9rem;">{provider_desc}</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                    st.markdown("### 📊 Performance")
                    metric_cols = st.columns(4)
                    with metric_cols[0]:
                        st.metric("Total Time", f"{elapsed_time:.1f}s")
                    with metric_cols[1]:
                        retrieval_time = result.get("retrieval_results", {}).get("retrieval_time_ms", 0) / 1000
                        st.metric("Retrieval", f"{retrieval_time:.1f}s")
                    with metric_cols[2]:
                        generation_time = llm_response.get("generation_time_ms", 0) / 1000
                        st.metric("Generation", f"{generation_time:.1f}s")
                    with metric_cols[3]:
                        num_contexts = result.get("num_contexts", 0)
                        st.metric("Contexts Used", num_contexts)

                    st.markdown("### 📚 Sources")
                    sources = result.get("sources", [])
                    if sources:
                        for source in sources:
                            st.markdown(f"- `{source}`")
                    else:
                        st.warning("No sources found")

                    with st.expander("🔍 View Retrieved Chunks"):
                        retrieval_results = result.get("retrieval_results", {}).get("results", [])
                        if retrieval_results:
                            for i, chunk in enumerate(retrieval_results, 1):
                                st.markdown(f"**Chunk {i}** (Relevance: {chunk.get('score', 0):.3f})")
                                st.markdown(f"*Source: `{chunk.get('source', 'unknown')}`, Page {chunk.get('page_number', 'N/A')}*")
                                st.text(chunk.get("text", ""))
                                st.divider()
                        else:
                            st.info("No chunks retrieved")
                else:
                    st.error(f"❌ Error: {response.text}")
            except requests.exceptions.Timeout:
                st.error("❌ Request timed out. Please try again.")
            except requests.exceptions.ConnectionError:
                st.error("❌ Cannot connect to API. Make sure the backend is running.")
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")

with tab2:
    st.header("Upload Medical Document")
    st.markdown("Upload a PDF document to add it to the knowledge base.")

    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

    if uploaded_file is not None:
        st.info(f"📄 Selected: **{uploaded_file.name}** ({uploaded_file.size / 1024:.1f} KB)")

        if st.button("🚀 Upload and Process", type="primary", use_container_width=True):
            with st.spinner("📥 Processing document..."):
                try:
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                    response = requests.post(
                        f"{API_URL}/ingest",
                        files=files,
                        timeout=300,
                    )

                    if response.status_code == 200:
                        result = response.json()
                        st.success("✅ Document processed successfully!")

                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Document", result["source_id"])
                        with col2:
                            st.metric("Chunks Created", result["total_chunks"])
                        with col3:
                            st.metric("Pages Processed", result["total_pages"])

                        st.info("💡 You can now ask questions about this document in the 'Ask Question' tab.")
                    else:
                        st.error(f"❌ Error: {response.text}")
                except requests.exceptions.Timeout:
                    st.error("❌ Upload timed out. Please try again.")
                except requests.exceptions.ConnectionError:
                    st.error("❌ Cannot connect to API. Make sure the backend is running.")
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")

st.divider()
st.markdown("""
<div style='text-align: center; color: #666; font-size: 0.9rem;'>
<p>🏥 Medical RAG System | Powered by Hybrid Search + Reranking + Smart Routing</p>
<p>Built with: PubMedBERT • BM42 • BGE Reranker • Phi-3.5 • Meditron 7B • YandexGPT</p>
</div>
""", unsafe_allow_html=True)