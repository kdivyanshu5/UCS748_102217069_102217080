import validators
import streamlit as st
import traceback

from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_classic.chains.summarize import load_summarize_chain
from langchain_community.document_loaders import YoutubeLoader, UnstructuredURLLoader


# ---------------------- Streamlit UI ---------------------- #
st.set_page_config(
    page_title="LangChain: Summarize Text From YT or Website",
    page_icon="🐧",
)
st.title("🐧 LangChain: Summarize Text From YT or Website")
st.subheader("Summarize URL")

# Sidebar: Groq API key
with st.sidebar:
    groq_api_key = st.text_input("Groq API Key", value="", type="password")

# Main input: URL
generic_url = st.text_input("https://youtube.com/... or https://example.com/...", label_visibility="collapsed")

# Base prompt (used as map_prompt)
base_prompt_template = """
Provide a clear and concise summary of the following content in about 300 words.

Content:
{text}
"""
base_prompt = PromptTemplate(template=base_prompt_template, input_variables=["text"])

# Combine prompt for map_reduce
combine_prompt_template = """
You are given several partial summaries of a longer piece of content.

Combine these partial summaries into ONE coherent, non-repetitive summary
of about 300 words that captures the key ideas and main points.

Partial summaries:
{text}
"""
combine_prompt = PromptTemplate(template=combine_prompt_template, input_variables=["text"])


# ---------------------- Button Logic ---------------------- #
if st.button("Summarize the Content from YT or Website"):
    # Basic validation
    if not groq_api_key.strip():
        st.error("Please provide your Groq API Key to get started.")
    elif not generic_url.strip():
        st.error("Please enter a URL (YouTube or website).")
    elif not validators.url(generic_url):
        st.error("Please enter a valid URL. It may be a YouTube video URL or a website URL.")
    else:
        try:
            with st.spinner("Loading content and generating summary..."):
                # Choose loader: YouTube vs generic webpage
                if "youtube.com" in generic_url or "youtu.be" in generic_url:
                    # No add_video_info to avoid pytube 400 errors
                    loader = YoutubeLoader.from_youtube_url(generic_url)
                else:
                    loader = UnstructuredURLLoader(
                        urls=[generic_url],
                        ssl_verify=False,
                        headers={
                            "User-Agent": (
                                "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_5_1) "
                                "AppleWebKit/537.36 (KHTML, like Gecko) "
                                "Chrome/116.0.0.0 Safari/537.36"
                            )
                        },
                    )

                # Load docs (transcript or page text)
                docs = loader.load()

                if not docs:
                    st.error("No content could be loaded from the given URL.")
                else:
                    # Instantiate Groq LLM *after* we know we have a key
                    llm = ChatGroq(
                        model="llama-3.1-8b-instant",
                        groq_api_key=groq_api_key,
                    )

                    # Map-reduce summarization chain with custom prompts
                    chain = load_summarize_chain(
                        llm,
                        chain_type="map_reduce",
                        map_prompt=base_prompt,
                        combine_prompt=combine_prompt,
                    )

                    output_summary = chain.run(docs)
                    st.success(output_summary)

        except Exception as e:
            st.error("Groq API call failed (or loader error).")
            st.code(repr(e))
            st.code(traceback.format_exc())
