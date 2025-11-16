import streamlit as st
import requests
from transformers import pipeline
import nltk

# Download required data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

# Set up the app
st.set_page_config(page_title="AI Text Summarizer", page_icon="📝")

st.title("📝 AI Text Summarizer")
st.write("Paste your text below and get an AI-powered summary!")

# Load AI model
@st.cache_resource
def load_summarizer():
    return pipeline("summarization", model="facebook/bart-large-cnn")

# Sidebar settings
st.sidebar.title("Settings")
max_length = st.sidebar.slider("Summary Length", 50, 300, 150)

# Text input
text = st.text_area("Enter text to summarize:", height=300, 
                   placeholder="Paste your article, essay, or any long text here...")

# Generate summary button
if st.button("✨ Generate Summary", type="primary"):
    if text.strip():
        with st.spinner("AI is summarizing your text..."):
            try:
                # Load model
                summarizer = load_summarizer()
                
                # Generate summary
                summary = summarizer(
                    text,
                    max_length=max_length,
                    min_length=30,
                    do_sample=False
                )[0]['summary_text']
                
                # Display results
                st.success("Summary Generated!")
                st.subheader("📄 Summary:")
                st.write(summary)
                
                # Show statistics
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Original Words", len(text.split()))
                with col2:
                    st.metric("Summary Words", len(summary.split()))
                
                # Download button
                st.download_button(
                    "📥 Download Summary",
                    summary,
                    file_name="ai_summary.txt"
                )
                
            except Exception as e:
                st.error(f"Error: {str(e)}")
    else:
        st.warning("Please enter some text first.")

# Footer
st.markdown("---")
st.markdown("Built with AI 🤖 using Streamlit")