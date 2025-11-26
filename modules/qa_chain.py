import faiss
import pickle
import re
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


# ----------------------------------------------------
# Clean repetitions
# ----------------------------------------------------
def clean_repetitions(text):
    """
    Removes repeated identical phrases like
    'I don’t know from the document.. I don’t know...'
    """
    text = re.sub(r'(\bI don’t know from the document\b[\.\s]*)+', 
                  "I don’t know from the document.", text, flags=re.IGNORECASE)
    text = re.sub(r"(\bI don't know from the document\b[\.\s]*)+", 
                  "I don't know from the document.", text, flags=re.IGNORECASE)
    return text.strip()


# ----------------------------------------------------
# Load models
# ----------------------------------------------------
def load_models(embedding_model, generation_model):
    """
    Loads both the embedding model (SentenceTransformer)
    and the generation model (Flan-T5 or any Seq2Seq LM).
    """
    print("🔹 Loading embedding model...")
    embedder = SentenceTransformer(embedding_model)

    print("🔹 Loading generation model...")
    tokenizer = AutoTokenizer.from_pretrained(generation_model)
    model = AutoModelForSeq2SeqLM.from_pretrained(generation_model)

    print("✅ Models loaded successfully.")
    return embedder, tokenizer, model


# ----------------------------------------------------
# Load FAISS vectorstore and metadata
# ----------------------------------------------------
def load_vectorstore(vector_path):
    """
    Loads FAISS index and its metadata from the vector store directory.
    """
    print("📂 Loading FAISS index and metadata...")
    index = faiss.read_index(f"{vector_path}/docs.index")

    with open(f"{vector_path}/metadata.pkl", "rb") as f:
        metadata = pickle.load(f)

    print(f"✅ Loaded {len(metadata)} document chunks.")
    return index, metadata


# ----------------------------------------------------
# Ask a Question (RAG Logic)
# ----------------------------------------------------
def ask_question(query, embedder, tokenizer, model, index, metadata, k=5):
    """
    Retrieve top-k chunks and generate a complete answer.
    """

    # 1️⃣ Encode query → embedding vector
    q_vec = embedder.encode([query], convert_to_numpy=True)
    D, I = index.search(q_vec, k)

    # 2️⃣ Retrieve top chunks (context)
    retrieved_chunks = [metadata[i] for i in I[0] if i < len(metadata)]
    context = "\n\n---\n\n".join(retrieved_chunks)

    if not context.strip():
        return "I don’t know from the document. (No relevant content found.)"

    # 3️⃣ Build strict prompt for the generator
    prompt = f"""
You are an assistant that answers ONLY using the provided context below.
If the context does not contain the answer, reply exactly:
"I don’t know from the document."

Context:
{context}

Question: {query}
Answer:
    """

    # 4️⃣ Tokenize the full prompt
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)

    # 5️⃣ Generate a longer, complete answer
    outputs = model.generate(
        **inputs,
        max_new_tokens=512,   # allow detailed responses
        min_length=100,       # prevent short one-line answers
        do_sample=False,      # deterministic output
        early_stopping=True
    )

    # 6️⃣ Decode model output
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

    # ✅ 7️⃣ Clean repetitive "I don’t know..." loops
    answer = clean_repetitions(answer)

    # 8️⃣ Handle abrupt truncations gracefully
    if answer.endswith(("sh", "th", "wh", ",")):
        answer += " ... (response truncated)"

    return answer
