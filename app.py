import streamlit as st
import re
from dotenv import load_dotenv

from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import TranscriptsDisabled, NoTranscriptFound

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.llms import HuggingFacePipeline

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

load_dotenv()

st.title("YouTube Transcript Translator")

def extract_youtube_id(url: str) -> str | None:
    pattern = r"(?:v=|\/)([0-9A-Za-z_-]{11}).*"
    match = re.search(pattern, url)
    return match.group(1) if match else None


input_url = st.text_input("Enter YouTube video link")

if st.button("Translate Transcript"):

    video_id = extract_youtube_id(input_url)

    if not video_id:
        st.error("Invalid YouTube link")
        st.stop()

    try:
        api = YouTubeTranscriptApi()
        transcript = api.fetch(video_id, languages=["en", "en-US", "hi", "ur"])
    except TranscriptsDisabled:
        st.error("Captions are disabled")
        st.stop()
    except NoTranscriptFound:
        st.error("No transcript found")
        st.stop()
    except Exception as e:
        st.error(f"Error: {e}")
        st.stop()

    transcript_text = " ".join(item.text for item in transcript)
    st.subheader("Original Transcript")
    st.write(transcript_text)

    # ---- LOCAL HF MODEL ----
    model_name = "facebook/nllb-200-distilled-600M"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    hf_model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    translator_pipeline = pipeline(
        task="translation",
        model=hf_model,
        tokenizer=tokenizer,
        src_lang="hin_Deva",
        tgt_lang="eng_Latn",
        max_length=400,
        device=-1
    )

    model = HuggingFacePipeline(pipeline=translator_pipeline)

    prompt1 = PromptTemplate(
        template="{text}",
        input_variables=["text", "user_defined_language"],
    )

    parser = StrOutputParser()
    chain = prompt1 | model | parser

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )

    chunks = text_splitter.split_text(transcript_text)

    results = []

    with st.spinner("Translating..."):
        for chunk in chunks:
            out = chain.invoke({
                "text": chunk,
                "user_defined_language": "English"
            })
            results.append(out)

    result = "\n".join(results)

    st.subheader("Translated Output")
    st.write(result)
