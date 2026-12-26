"""
Quick visual demo.

Run:
    streamlit run streamlit_app.py
"""
import streamlit as st
from src.agent.sentiment_agent import get_agent

st.set_page_config(page_title="Sentiment Analysis AI Agent", page_icon="🧠")
st.title(" Sentiment Analysis AI Agent")
st.caption("Open-source Hugging Face models · RoBERTa sentiment + DistilRoBERTa emotion + BART-MNLI aspects")

agent = get_agent()

text = st.text_area("Enter text to analyze", height=120, placeholder="Type or paste a review, tweet, or feedback...")
col1, col2 = st.columns(2)
include_emotion = col1.checkbox("Include emotion", value=True)
include_aspects = col2.checkbox("Include aspects", value=False)

if st.button("Analyze", type="primary") and text.strip():
    with st.spinner("Running agent..."):
        result = agent.analyze(text, include_emotion=include_emotion, include_aspects=include_aspects)

    label = result["sentiment"]["label"]
    emoji = {"positive": "😊", "negative": "😠", "neutral": "😐", "uncertain": "🤔"}.get(label, "")
    st.subheader(f"{emoji} {label.capitalize()}  ({result['sentiment']['score']:.0%} confidence)")
    st.write(result["explanation"])

    st.bar_chart(result["sentiment"]["scores"])

    if result.get("emotion"):
        st.markdown(f"**Dominant emotion:** {result['emotion']['label']} ({result['emotion']['score']:.0%})")

    if result.get("aspects"):
        st.markdown("**Top aspects detected:**")
        for a in result["aspects"]:
            st.write(f"- {a['aspect']} (relevance {a['relevance']:.0%})")

    with st.expander("Raw JSON"):
        st.json(result)
