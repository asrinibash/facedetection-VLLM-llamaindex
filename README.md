# Face Detection & RAG Security System

An airport surveillance application that uses face detection, identity matching, and RAG (Retrieval-Augmented Generation) for security clearance decisions.

## 🚀 Features

- **Face Detection & Recognition**: Detect and identify individuals from images
- **Identity Matching**: Match faces against a known database
- **RAG-Based Security Decisions**: Use Groq LLM to make security clearance decisions based on policies
- **Comprehensive Error Handling**: Graceful degradation and detailed error messages
- **Configuration Management**: Environment-based configuration with validation

## 📋 Prerequisites

- Python 3.10 or higher
- [uv](https://github.com/astral-sh/uv) package manager (recommended) or pip
- Groq API key ([Get one here](https://console.groq.com/keys))

## 🛠️ Setup

### 1. Clone the Repository

```bash
git clone <repository-url>
cd facedetection-VLLM-llamaindex
```

### 2. Install Dependencies

Using uv (recommended):
```bash
uv sync
```

Using pip:
```bash
pip install -e .
```

### 3. Configure Environment Variables

Copy the example environment file:
```bash
cp .env.example .env
```

Edit `.env` and add your Groq API key:
```bash
GROQ_API_KEY=your_groq_api_key_here
```

**Required:**
- `GROQ_API_KEY` - Your Groq API key

**Optional (with defaults):**
- `GROQ_MODEL` - Model to use (default: `llama-3.3-70b-versatile`)
- `LLM_TEMPERATURE` - Temperature for responses (default: `0.0`)
- `DOCUMENTS_PATH` - Path to documents (default: `data/documents`)
- `INDEX_PATH` - Path to vector index (default: `data/document_index`)
- `CHUNK_SIZE` - Document chunk size (default: `512`)
- `RETRIEVAL_TOP_K` - Number of results to retrieve (default: `5`)
- `LOG_LEVEL` - Logging level (default: `INFO`)

### 4. Add Security Policy Documents

Create the documents directory and add your security policy documents:

```bash
mkdir -p data/documents
```

Add your policy documents (txt, pdf, md, etc.) to `data/documents/`. These will be used by the RAG system to make security decisions.

Example document structure:
```
data/documents/
├── airport_security_policy.txt
├── access_levels.md
└── gate_restrictions.pdf
```

### 5. Build the Vector Index

Build the vector index from your documents:

```bash
python -m rag.indexes
```

This will:
- Load all documents from `data/documents/`
- Split them into chunks
- Create embeddings
- Build and persist the vector index to `data/document_index/`

## 🏃 Running the Application

### Test Configuration

Verify your configuration is correct:

```bash
python config.py
```

### Test RAG Pipeline

Test the RAG query engine:

```bash
python -m rag.query_engine
```

### Start the API Server

```bash
uvicorn api.main:app --reload
```

The API will be available at `http://localhost:8000`

## 📡 API Endpoints

### POST `/recognize`

Upload an image for face recognition and security clearance.

**Request:**
- Method: `POST`
- Content-Type: `multipart/form-data`
- Body: `file` (image file)

**Response:**

Success (Known User):
```json
{
  "status": "KNOWN_USER",
  "user": {
    "user_id": "user123",
    "name": "John Doe",
    "role": "staff",
    "access_level": "high"
  },
  "decision": "ALLOW - User has high access level and staff role...",
  "confidence_distance": 0.23
}
```

No Face Detected:
```json
{
  "status": "NO_FACE_DETECTED",
  "message": "No face found in image. Please ensure the image contains a clear, visible face."
}
```

Unknown User:
```json
{
  "status": "UNKNOWN_USER",
  "message": "Face not recognized in the system",
  "distance": 0.87
}
```

## 🏗️ Project Structure

```
facedetection-VLLM-llamaindex/
├── api/                    # FastAPI routes and endpoints
│   ├── routes.py          # Main API routes
│   └── main.py            # FastAPI app initialization
├── rag/                   # RAG layer
│   ├── ingest.py         # Document loading
│   ├── indexes.py        # Vector index management
│   ├── query_engine.py   # Query engine with Groq LLM
│   └── retriever.py      # Document retrieval
├── vision/               # Computer vision modules
│   ├── face_detection.py
│   ├── face_alignment.py
│   └── face_embedding.py
├── identity/             # Identity management
│   ├── identity_matcher.py
│   ├── identity_repository.py
│   └── vector_store.py
├── data/                 # Data storage
│   ├── documents/       # Policy documents (add your files here)
│   └── document_index/  # Vector index (auto-generated)
├── config.py            # Configuration management
├── .env.example         # Environment variables template
└── pyproject.toml       # Project dependencies
```

## 🔧 Configuration Details

### Groq Models

Available models (configure via `GROQ_MODEL`):
- `llama-3.3-70b-versatile` (default) - Best for complex reasoning
- `llama-3.1-70b-versatile` - Good balance of speed and quality
- `mixtral-8x7b-32768` - Faster, good for simpler tasks

### Logging

Set `LOG_LEVEL` in `.env`:
- `DEBUG` - Detailed debugging information
- `INFO` - General information (default)
- `WARNING` - Warning messages only
- `ERROR` - Error messages only
- `CRITICAL` - Critical errors only

## 🐛 Troubleshooting

### "GROQ_API_KEY is required" Error

Make sure you've:
1. Created a `.env` file (copy from `.env.example`)
2. Added your Groq API key to `.env`
3. The key is valid and not expired

### "No documents found" Error

Make sure you've:
1. Created the `data/documents/` directory
2. Added at least one document file
3. The files are in a supported format (txt, pdf, md, etc.)

### "Index not found" Error

Build the index first:
```bash
python -m rag.indexes
```

### Dependency Conflicts

If you encounter dependency conflicts:
```bash
# Clear the lock file and reinstall
rm uv.lock
uv sync
```

## 📝 Development

### Running Tests

```bash
# Test individual modules
python -m rag.ingest
python -m rag.indexes
python -m rag.retriever
python -m rag.query_engine
```

### Rebuilding the Index

If you update your documents, rebuild the index:
```bash
python -c "from rag.indexes import rebuild_index; rebuild_index()"
```

## 🔒 Security Notes

- Never commit your `.env` file (it's in `.gitignore`)
- Keep your Groq API key secure
- Rotate API keys regularly
- Use environment-specific `.env` files for different deployments

## 📄 License

See [LICENSE](LICENSE) file for details.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📞 Support

For issues and questions:
- Check the troubleshooting section above
- Review error logs in `logs/` directory
- Check Groq API status: https://status.groq.com/
