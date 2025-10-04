import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
import tempfile
import os
from pathlib import Path
import speech_recognition as sr
from gtts import gTTS
import base64
from io import BytesIO
from dotenv import load_dotenv
import re

# Load environment variables from .env file
load_dotenv()

# Guardrail function to detect and redact personal information
def apply_guardrails(text):
    """Detect and redact personal information from text."""
    if not st.session_state.enable_guardrails:
        return text, []
    
    detected_info = []
    redacted_text = text
    
    # Email pattern
    email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
    emails = re.findall(email_pattern, text)
    if emails:
        detected_info.append(f"Email(s): {len(emails)} found")
        redacted_text = re.sub(email_pattern, '[EMAIL_REDACTED]', redacted_text)
    
    # Phone number patterns (various formats)
    phone_patterns = [
        r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',  # 123-456-7890 or 1234567890
        r'\b\(\d{3}\)\s*\d{3}[-.]?\d{4}\b',  # (123) 456-7890
        r'\b\+\d{1,3}[-.]?\d{1,14}\b',  # International format
    ]
    for pattern in phone_patterns:
        phones = re.findall(pattern, text)
        if phones:
            detected_info.append(f"Phone(s): {len(phones)} found")
            redacted_text = re.sub(pattern, '[PHONE_REDACTED]', redacted_text)
    
    # Password-like patterns (common password keywords)
    password_pattern = r'(?i)(password|passwd|pwd)\s*[:=]?\s*[\S]+'
    passwords = re.findall(password_pattern, text)
    if passwords:
        detected_info.append(f"Password reference(s): {len(passwords)} found")
        redacted_text = re.sub(password_pattern, '[PASSWORD_REDACTED]', redacted_text)
    
    # SSN pattern (US Social Security Number)
    ssn_pattern = r'\b\d{3}-\d{2}-\d{4}\b'
    ssns = re.findall(ssn_pattern, text)
    if ssns:
        detected_info.append(f"SSN(s): {len(ssns)} found")
        redacted_text = re.sub(ssn_pattern, '[SSN_REDACTED]', redacted_text)
    
    # Credit card pattern (basic)
    cc_pattern = r'\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b'
    ccs = re.findall(cc_pattern, text)
    if ccs:
        detected_info.append(f"Credit Card(s): {len(ccs)} found")
        redacted_text = re.sub(cc_pattern, '[CARD_REDACTED]', redacted_text)
    
    return redacted_text, detected_info

# Page configuration
st.set_page_config(
    page_title="PDF Q&A Assistant",
    page_icon="📄",
    layout="wide"
)

# Initialize session state
if 'conversation' not in st.session_state:
    st.session_state.conversation = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'processed_pdf' not in st.session_state:
    st.session_state.processed_pdf = False
if 'pdf_name' not in st.session_state:
    st.session_state.pdf_name = None
if 'chunk_size' not in st.session_state:
    st.session_state.chunk_size = 1000
if 'chunk_overlap' not in st.session_state:
    st.session_state.chunk_overlap = 200
if 'temperature' not in st.session_state:
    st.session_state.temperature = 0.0
if 'top_p' not in st.session_state:
    st.session_state.top_p = 1.0
if 'enable_guardrails' not in st.session_state:
    st.session_state.enable_guardrails = True

# Sidebar for API key and PDF upload
with st.sidebar:
    st.title("📄 PDF Q&A Assistant")
    st.markdown("---")
    
    # API Key input
    openai_api_key = st.text_input(
        "OpenAI API Key",
        type="password",
        help="Enter your OpenAI API key"
    )
    
    st.markdown("---")
    
    # Advanced Settings
    with st.expander("⚙️ Advanced Settings"):
        st.markdown("**Chunking Settings**")
        chunk_size = st.slider(
            "Chunk Size",
            min_value=100,
            max_value=2000,
            value=st.session_state.chunk_size,
            step=100,
            help="Size of text chunks for processing"
        )
        
        chunk_overlap = st.slider(
            "Chunk Overlap",
            min_value=0,
            max_value=500,
            value=st.session_state.chunk_overlap,
            step=50,
            help="Overlap between consecutive chunks"
        )
        
        st.markdown("**LLM Settings**")
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=2.0,
            value=st.session_state.temperature,
            step=0.1,
            help="Controls randomness: 0 = focused, 2 = creative"
        )
        
        top_p = st.slider(
            "Top P",
            min_value=0.0,
            max_value=1.0,
            value=st.session_state.top_p,
            step=0.05,
            help="Nucleus sampling: lower = more focused"
        )
        
        st.markdown("**Security Settings**")
        enable_guardrails = st.checkbox(
            "Enable Guardrails",
            value=st.session_state.enable_guardrails,
            help="Automatically redact personal info (emails, phones, passwords, SSN, credit cards)"
        )
        
        # Update session state when values change
        if chunk_size != st.session_state.chunk_size:
            st.session_state.chunk_size = chunk_size
            st.session_state.processed_pdf = False  # Require reprocessing
        
        if chunk_overlap != st.session_state.chunk_overlap:
            st.session_state.chunk_overlap = chunk_overlap
            st.session_state.processed_pdf = False  # Require reprocessing
        
        if temperature != st.session_state.temperature:
            st.session_state.temperature = temperature
        
        if top_p != st.session_state.top_p:
            st.session_state.top_p = top_p
        
        if enable_guardrails != st.session_state.enable_guardrails:
            st.session_state.enable_guardrails = enable_guardrails
    
    st.markdown("---")
    
    # PDF Upload
    uploaded_file = st.file_uploader(
        "Upload PDF Document",
        type=['pdf'],
        help="Upload a PDF with minimum 10 pages"
    )
    
    if uploaded_file and openai_api_key:
        if st.button("Process PDF", type="primary"):
            with st.spinner("Processing PDF..."):
                try:
                    # Save uploaded file temporarily
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
                        tmp_file.write(uploaded_file.read())
                        tmp_file_path = tmp_file.name
                    
                    # Load PDF
                    loader = PyPDFLoader(tmp_file_path)
                    pages = loader.load()
                    
                    # Limit to maximum 10 pages for processing
                    max_pages = min(len(pages), 10)
                    pages_to_process = pages[:max_pages]
                    
                    # Process PDF (works with any number of pages, max 10)
                    if len(pages) > 10:
                        st.warning(f"📄 PDF has {len(pages)} pages. Processing first {max_pages} pages only.")
                    elif len(pages) == 1:
                        st.info(f"📄 Processing {len(pages)} page.")
                    else:
                        st.info(f"📄 Processing {len(pages)} pages.")
                    
                    # Split text into chunks using user-defined settings
                    text_splitter = RecursiveCharacterTextSplitter(
                        chunk_size=st.session_state.chunk_size,
                        chunk_overlap=st.session_state.chunk_overlap,
                        length_function=len
                    )
                    chunks = text_splitter.split_documents(pages_to_process)
                    st.info(f"📦 Created {len(chunks)} chunks (size: {st.session_state.chunk_size}, overlap: {st.session_state.chunk_overlap})")
                    
                    # Create embeddings and vector store
                    embeddings = OpenAIEmbeddings(openai_api_key=openai_api_key)
                    vectorstore = FAISS.from_documents(chunks, embeddings)
                    
                    # Create conversation chain
                    memory = ConversationBufferMemory(
                        memory_key='chat_history',
                        return_messages=True,
                        output_key='answer'
                    )
                    
                    llm = ChatOpenAI(
                        model_name='gpt-3.5-turbo',
                        temperature=st.session_state.temperature,
                        top_p=st.session_state.top_p,
                        openai_api_key=openai_api_key
                    )
                    
                    st.session_state.conversation = ConversationalRetrievalChain.from_llm(
                        llm=llm,
                        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
                        memory=memory,
                        return_source_documents=True,
                        verbose=True
                    )
                    
                    st.session_state.processed_pdf = True
                    st.session_state.pdf_name = uploaded_file.name
                    st.success(f"✅ Processed {max_pages} pages successfully!")
                    
                    # Cleanup
                    os.unlink(tmp_file_path)
                    
                except Exception as e:
                    st.error(f"Error processing PDF: {str(e)}")
    
    st.markdown("---")
    st.markdown("### 📊 Statistics")
    if st.session_state.processed_pdf:
        st.info(f"📄 **Document:** {st.session_state.pdf_name}")
        st.info(f"💬 **Questions Asked:** {len(st.session_state.chat_history)}")
        st.info(f"⚙️ **Chunk Size:** {st.session_state.chunk_size}")
        st.info(f"🔄 **Overlap:** {st.session_state.chunk_overlap}")
        st.info(f"🌡️ **Temperature:** {st.session_state.temperature}")
        st.info(f"🎯 **Top P:** {st.session_state.top_p}")
        guardrail_status = "✅ Enabled" if st.session_state.enable_guardrails else "❌ Disabled"
        st.info(f"🛡️ **Guardrails:** {guardrail_status}")

# Main chat interface
st.title("💬 Chat with Your PDF")

if not openai_api_key:
    st.warning("⚠️ Please enter your OpenAI API key in the sidebar to continue.")
elif not st.session_state.processed_pdf:
    st.info("👆 Upload a PDF document in the sidebar to get started.")
else:
    # Display chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])
    
    # Voice input button
    use_voice = st.button("🎤 Voice Input")
    
    # Handle voice input
    if use_voice:
        with st.spinner("Listening..."):
            try:
                recognizer = sr.Recognizer()
                with sr.Microphone() as source:
                    st.info("🎤 Speak now...")
                    audio = recognizer.listen(source, timeout=5)
                    user_question = recognizer.recognize_google(audio)
                    st.success(f"You said: {user_question}")
                    
                    # Process the voice input immediately
                    if user_question:
                        # Apply guardrails to user question
                        processed_question, detected_info = apply_guardrails(user_question)
                        
                        # Show warning if personal info detected
                        if detected_info:
                            st.warning(f"🛡️ Guardrails Active: {', '.join(detected_info)}")
                        
                        st.session_state.chat_history.append({
                            "role": "user",
                            "content": user_question
                        })
                        
                        with st.chat_message("user"):
                            st.write(user_question)
                        
                        # Generate response
                        with st.chat_message("assistant"):
                            with st.spinner("Thinking..."):
                                try:
                                    response = st.session_state.conversation({
                                        "question": processed_question
                                    })
                                    
                                    answer = response['answer']
                                    
                                    # Apply guardrails to assistant response
                                    filtered_answer, answer_detected_info = apply_guardrails(answer)
                                    
                                    # Show what was filtered in the response
                                    if answer_detected_info:
                                        st.error(f"🚨 Personal info detected in response: {', '.join(answer_detected_info)}")
                                        st.write(filtered_answer)
                                    else:
                                        st.write(answer)
                                    
                                    # Add assistant response to chat history (use filtered if guardrails active)
                                    st.session_state.chat_history.append({
                                        "role": "assistant",
                                        "content": filtered_answer if answer_detected_info else answer
                                    })
                                    
                                    # Generate voice response (use filtered answer if available)
                                    try:
                                        voice_text = filtered_answer if answer_detected_info else answer
                                        tts = gTTS(text=voice_text, lang='en', slow=False)
                                        audio_fp = BytesIO()
                                        tts.write_to_fp(audio_fp)
                                        audio_fp.seek(0)
                                        
                                        # Play audio
                                        audio_str = base64.b64encode(audio_fp.read()).decode()
                                        audio_html = f'''
                                        <audio autoplay>
                                            <source src="data:audio/mp3;base64,{audio_str}" type="audio/mp3">
                                        </audio>
                                        '''
                                        st.markdown(audio_html, unsafe_allow_html=True)
                                    except Exception as e:
                                        st.warning(f"Could not generate voice response: {str(e)}")
                                    
                                    # Show source documents (expandable)
                                    with st.expander("📚 View Source Context"):
                                        for i, doc in enumerate(response['source_documents']):
                                            st.markdown(f"**Source {i+1}:**")
                                            st.text(doc.page_content[:500] + "...")
                                            st.markdown("---")
                                except Exception as e:
                                    st.error(f"Error generating response: {str(e)}")
                    
            except sr.UnknownValueError:
                st.error("Could not understand audio")
            except sr.RequestError as e:
                st.error(f"Could not request results; {e}")
            except Exception as e:
                st.error(f"Error: {str(e)}")

# Chat input (must be at the top level, not inside conditionals)
if openai_api_key and st.session_state.processed_pdf:
    user_question = st.chat_input("Ask a question about your PDF...")
    
    # Process question from text input
    if user_question:
        # Apply guardrails to user question
        processed_question, detected_info = apply_guardrails(user_question)
        
        # Show warning if personal info detected
        if detected_info:
            st.warning(f"🛡️ Guardrails Active: {', '.join(detected_info)}")
        
        # Add user message to chat
        st.session_state.chat_history.append({
            "role": "user",
            "content": user_question
        })
        
        with st.chat_message("user"):
            st.write(user_question)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = st.session_state.conversation({
                        "question": processed_question
                    })
                    
                    answer = response['answer']
                    
                    # Apply guardrails to assistant response
                    filtered_answer, answer_detected_info = apply_guardrails(answer)
                    
                    # Show what was filtered in the response
                    if answer_detected_info:
                        st.error(f"🚨 Personal info detected in response: {', '.join(answer_detected_info)}")
                        st.write(filtered_answer)
                    else:
                        st.write(answer)
                    
                    # Add assistant response to chat history (use filtered if guardrails active)
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": filtered_answer if answer_detected_info else answer
                    })
                    
                    # Generate voice response (use filtered answer if available)
                    try:
                        voice_text = filtered_answer if answer_detected_info else answer
                        tts = gTTS(text=voice_text, lang='en', slow=False)
                        audio_fp = BytesIO()
                        tts.write_to_fp(audio_fp)
                        audio_fp.seek(0)
                        
                        # Play audio
                        audio_str = base64.b64encode(audio_fp.read()).decode()
                        audio_html = f'''
                        <audio autoplay>
                            <source src="data:audio/mp3;base64,{audio_str}" type="audio/mp3">
                        </audio>
                        '''
                        st.markdown(audio_html, unsafe_allow_html=True)
                    except Exception as e:
                        st.warning(f"Could not generate voice response: {str(e)}")
                    
                    # Show source documents (expandable)
                    with st.expander("📚 View Source Context"):
                        for i, doc in enumerate(response['source_documents']):
                            st.markdown(f"**Source {i+1}:**")
                            st.text(doc.page_content[:500] + "...")
                            st.markdown("---")
                
                except Exception as e:
                    st.error(f"Error generating response: {str(e)}")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center'>
        <p>Built with Streamlit, LangChain & OpenAI | 
        <a href='https://github.com/yourusername/pdf-qa-assistant'>GitHub</a></p>
    </div>
    """,
    unsafe_allow_html=True
)