# 📄 PDF Q&A Assistant

A powerful web application that allows users to upload PDF documents and ask questions about their content using natural language processing. Built with Streamlit, LangChain, and OpenAI's GPT models.

## ✨ Features

### 🔍 **Smart PDF Processing**
- Upload and process PDF documents (up to 10 pages)
- Intelligent text chunking with configurable size and overlap
- Semantic search using FAISS vector store and OpenAI embeddings
- Support for multiple PDF formats and layouts

### 💬 **Interactive Q&A Interface**
- Ask questions about your PDF content in natural language
- Maintains conversation context and chat history
- Real-time responses with source document citations
- Configurable AI parameters (temperature, top-p)

### 🎤 **Voice Integration**
- **Voice Input**: Ask questions using speech recognition
- **Voice Output**: Listen to AI responses with text-to-speech
- Supports multiple languages and clear audio playback

### 🛡️ **Privacy & Security**
- **Guardrails System**: Automatically detects and redacts personal information
- Protects sensitive data including:
  - Email addresses
  - Phone numbers
  - Password references
  - Social Security Numbers
  - Credit card numbers
- Configurable privacy settings

### 📊 **Analytics Dashboard**
- Real-time processing statistics
- Document information and page count
- Chat history and question tracking
- Current AI model settings

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- OpenAI API key

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/pdf-qa-assistant.git
   cd pdf-qa-assistant
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables**
   ```bash
   cp .env.example .env
   # Add your OpenAI API key to .env file
   ```

4. **Run the application**
   ```bash
   streamlit run app.py
   ```

5. **Open your browser** and navigate to `http://localhost:8501`

## 📋 Usage

1. **Upload PDF**: Use the sidebar to upload your PDF document
2. **Configure Settings**: Adjust chunk size, AI temperature, and privacy settings
3. **Ask Questions**: Type your questions or use voice input
4. **Get Answers**: Receive contextual responses with source citations
5. **Voice Responses**: Click the speaker icon to hear AI responses

## 🛠️ Configuration

### AI Model Settings
- **Chunk Size**: Text segmentation size (default: 1000)
- **Chunk Overlap**: Overlapping text between chunks (default: 200)
- **Temperature**: AI creativity/randomness (0.0 - 1.0)
- **Top-P**: Response diversity (0.0 - 1.0)

### Privacy Settings
- **Guardrails**: Enable/disable personal information detection
- **Redaction**: Automatically removes sensitive data from responses

## 🔧 Technical Architecture

- **Frontend**: Streamlit web interface
- **AI Framework**: LangChain with OpenAI GPT-3.5-turbo
- **Vector Store**: FAISS for semantic search
- **Document Processing**: PyPDF2 and PDFPlumber
- **Audio Processing**: Speech Recognition and gTTS
- **Privacy**: Custom regex-based guardrail system

## 📚 Dependencies

- `streamlit` - Web framework
- `langchain` - AI orchestration
- `langchain-openai` - OpenAI integration
- `faiss-cpu` - Vector similarity search
- `pypdf` / `pypdf2` - PDF processing
- `speech-recognition` - Voice input
- `gtts` - Text-to-speech
- `python-dotenv` - Environment management

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Built with [Streamlit](https://streamlit.io/)
- Powered by [LangChain](https://langchain.com/) and [OpenAI](https://openai.com/)
- Inspired by modern conversational AI applications

---

⭐ **Star this repo** if you find it helpful!
