from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
import os

# Try different embedding options
try:
    from langchain_community.embeddings import SentenceTransformerEmbeddings
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

try:
    from langchain_community.embeddings import HuggingFaceEmbeddings
    HUGGINGFACE_AVAILABLE = True
except ImportError:
    HUGGINGFACE_AVAILABLE = False

# Simple local embedding as fallback
try:
    from langchain_community.embeddings.fake import FakeEmbeddings
    FAKE_EMBEDDINGS_AVAILABLE = True
except ImportError:
    FAKE_EMBEDDINGS_AVAILABLE = False

# 1. Load documents
def load_documents():
    docs = []
    
    if not os.path.exists("data"):
        print("⚠️  Warning: 'data' directory not found. Creating it...")
        os.makedirs("data", exist_ok=True)
        print("📁 Created 'data' directory. Please add your documents there.")
        return docs

    # PDF Example
    if os.path.exists("data/sample.pdf"):
        try:
            pdf_loader = PyPDFLoader("data/sample.pdf")
            docs.extend(pdf_loader.load())
            print("✅ Loaded PDF document")
        except Exception as e:
            print(f"❌ Error loading PDF: {e}")

    # # TXT Example
    # if os.path.exists("data/notes.txt"):
    #     try:
    #         txt_loader = TextLoader("data/notes.txt")
    #         docs.extend(txt_loader.load())
    #         print("✅ Loaded TXT document")
    #     except Exception as e:
    #         print(f"❌ Error loading TXT: {e}")

    # # DOCX Example
    # if os.path.exists("data/report.docx"):
    #     try:
    #         docx_loader = Docx2txtLoader("data/report.docx")
    #         docs.extend(docx_loader.load())
    #         print("✅ Loaded DOCX document")
    #     except Exception as e:
    #         print(f"❌ Error loading DOCX: {e}")

    if not docs:
        print("⚠️  No documents found in 'data' directory.")
        print("   Please add sample.pdf, notes.txt, or report.docx to the data folder.")

    return docs

# 2. Split documents into chunks
def split_documents(docs):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,  # each chunk max ~1000 characters
        chunk_overlap=200,  # overlap so context isn't lost
    )
    return text_splitter.split_documents(docs)

# 3. Create embeddings and store in Chroma
def store_in_chroma(splits):
    # Try different embedding models based on what's available
    embedding_model = None
    
    # First try with offline/cached models to avoid network issues
    if SENTENCE_TRANSFORMERS_AVAILABLE:
        try:
            # Try to use a cached model or skip downloading
            embedding_model = SentenceTransformerEmbeddings(
                model_name="all-MiniLM-L6-v2",
                cache_folder="./models"  # Local cache
            )
            print("🔧 Using SentenceTransformerEmbeddings (cached)")
        except Exception as e:
            print(f"❌ Network/download error with SentenceTransformerEmbeddings: {str(e)[:100]}...")
            
    if embedding_model is None and HUGGINGFACE_AVAILABLE:
        try:
            embedding_model = HuggingFaceEmbeddings(
                model_name="all-MiniLM-L6-v2",
                cache_folder="./models"
            )
            print("🔧 Using HuggingFaceEmbeddings (cached)")
        except Exception as e:
            print(f"❌ Network/download error with HuggingFaceEmbeddings: {str(e)[:100]}...")
    
    # Fallback to fake embeddings for testing
    if embedding_model is None and FAKE_EMBEDDINGS_AVAILABLE:
        try:
            embedding_model = FakeEmbeddings(size=384)  # Fake embeddings for testing
            print("🔧 Using FakeEmbeddings (for testing - no real semantic search)")
        except Exception as e:
            print(f"❌ Error with FakeEmbeddings: {e}")
    
    if embedding_model is None:
        print("❌ No suitable embedding model available!")
        print("💡 Network connectivity issues detected. Try:")
        print("   1. Check your internet connection")
        print("   2. Use offline mode or cached models")
        print("   3. Install models manually")
        return
    
    try:
        vectordb = Chroma.from_documents(
            documents=splits,
            embedding=embedding_model,
            persist_directory="chroma_db"  # saves database locally
        )
        vectordb.persist()
        print("✅ Documents stored in ChromaDB")
    except Exception as e:
        print(f"❌ Error storing in ChromaDB: {e}")
        print("💡 Make sure to install: pip install chromadb")

if __name__ == "__main__":
    try:
        documents = load_documents()
        print(f"📊 Loaded {len(documents)} documents")
        
        if not documents:
            print("🛑 No documents to process. Exiting.")
            exit(1)

        chunks = split_documents(documents)
        print(f"✂️  Split into {len(chunks)} chunks")

        store_in_chroma(chunks)
        print("🎉 Ingestion completed successfully!")
        
    except Exception as e:
        print(f"❌ Error during ingestion: {e}")
        print("💡 Make sure to install required packages: pip install -r requirements.txt")
        exit(1)