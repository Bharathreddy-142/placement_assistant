import streamlit as st
import ollama
import os

# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="Placement AI Assistant",
    page_icon="🎯",
    layout="wide"
)


# ---------------------------------------------------------
# CUSTOM CSS - PROFESSIONAL UI
# ---------------------------------------------------------

st.markdown("""
<style>

/* Main application background */
.stApp {
    background:
        radial-gradient(circle at 10% 20%, rgba(99, 102, 241, 0.12), transparent 30%),
        radial-gradient(circle at 90% 80%, rgba(14, 165, 233, 0.10), transparent 30%),
        #080b14;
    color: #f8fafc;
}

/* Main container */
.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Header */
.main-header {
    padding: 30px 35px;
    border-radius: 20px;
    background: linear-gradient(
        135deg,
        rgba(79, 70, 229, 0.22),
        rgba(14, 165, 233, 0.12)
    );
    border: 1px solid rgba(148, 163, 184, 0.15);
    margin-bottom: 25px;
}

.main-title {
    font-size: 42px;
    font-weight: 800;
    margin-bottom: 8px;
    background: linear-gradient(90deg, #818cf8, #38bdf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.main-subtitle {
    font-size: 17px;
    color: #94a3b8;
    line-height: 1.6;
}

/* Cards */
.feature-card {
    background: rgba(15, 23, 42, 0.75);
    border: 1px solid rgba(148, 163, 184, 0.13);
    padding: 20px;
    border-radius: 16px;
    min-height: 135px;
    transition: all 0.3s ease;
}

.feature-card:hover {
    border-color: rgba(99, 102, 241, 0.7);
    transform: translateY(-3px);
}

.feature-icon {
    font-size: 28px;
    margin-bottom: 8px;
}

.feature-title {
    font-size: 17px;
    font-weight: 700;
    color: #f8fafc;
    margin-bottom: 6px;
}

.feature-text {
    color: #94a3b8;
    font-size: 14px;
}

/* User message */
.user-message {
    background: linear-gradient(135deg, #4338ca, #2563eb);
    padding: 15px 18px;
    border-radius: 18px 18px 4px 18px;
    margin: 10px 0 10px auto;
    max-width: 75%;
    color: white;
}

/* Assistant message */
.assistant-message {
    background: rgba(30, 41, 59, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.15);
    padding: 16px 18px;
    border-radius: 18px 18px 18px 4px;
    margin: 10px auto 15px 0;
    max-width: 85%;
    color: #e2e8f0;
}

/* Status */
.status-online {
    background: rgba(34, 197, 94, 0.12);
    border: 1px solid rgba(34, 197, 94, 0.25);
    color: #4ade80;
    padding: 8px 12px;
    border-radius: 10px;
    font-size: 14px;
}

/* Input */
.stTextInput input {
    background: rgba(15, 23, 42, 0.9) !important;
    border: 1px solid rgba(148, 163, 184, 0.2) !important;
    color: white !important;
    border-radius: 12px !important;
    padding: 14px !important;
}

/* Buttons */
.stButton > button {
    width: 100%;
    border-radius: 10px;
    border: 1px solid rgba(99, 102, 241, 0.4);
    background: rgba(79, 70, 229, 0.12);
    color: #c7d2fe;
    transition: 0.2s;
}

.stButton > button:hover {
    background: rgba(79, 70, 229, 0.3);
    border-color: #818cf8;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #0b0f1a;
    border-right: 1px solid rgba(148, 163, 184, 0.12);
}

</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------

st.markdown("""
<div class="main-header">
    <div class="main-title">🎯 Placement AI Assistant</div>
    <div class="main-subtitle">
        Your intelligent placement preparation companion powered by
        Retrieval-Augmented Generation and Ollama.
        Ask questions about DSA, technical interviews, aptitude,
        HR rounds, resumes, projects and core CS subjects.
    </div>
</div>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# MODEL CONFIGURATIONS
# Same format as original code
# ---------------------------------------------------------

EMBEDDING_MODEL = 'hf.co/CompendiumLabs/bge-base-en-v1.5-gguf'

LANGUAGE_MODEL = 'hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF:latest'


# ---------------------------------------------------------
# 1. VECTOR DB SETUP & CACHING
# Same architecture as original code
# ---------------------------------------------------------

@st.cache_resource
def initialize_vector_db():

    """Loads placement dataset and computes embeddings once."""

    dataset_path = 'placement-knowledge.txt'

    # Create fallback dataset if file does not exist
    if not os.path.exists(dataset_path):

        placement_data = [

            # DSA
            "A stack follows LIFO, meaning Last In First Out. Common operations are push, pop, peek and isEmpty.",

            "A queue follows FIFO, meaning First In First Out. Common operations are enqueue, dequeue, front and rear.",

            "Binary search works only on sorted data and has a time complexity of O(log n).",

            "Linear search checks elements one by one and has a worst-case time complexity of O(n).",

            "Bubble sort repeatedly compares adjacent elements and swaps them when they are in the wrong order. Its worst-case time complexity is O(n squared).",

            "A linked list stores elements as nodes where each node contains data and a reference to the next node.",

            "Recursion is a programming technique where a function calls itself until it reaches a base condition.",

            # OOP
            "The four pillars of Object-Oriented Programming are Encapsulation, Abstraction, Inheritance and Polymorphism.",

            "Encapsulation combines data and methods into a single unit such as a class and controls access to internal data.",

            "Inheritance allows one class to acquire properties and methods from another class.",

            "Polymorphism allows the same interface or method name to have different implementations.",

            # DBMS
            "DBMS stands for Database Management System and is software used to store, organize, retrieve and manage data.",

            "A primary key uniquely identifies every record in a database table and cannot contain duplicate or null values.",

            "A foreign key creates a relationship between two database tables by referencing the primary key of another table.",

            "Normalization reduces data redundancy and improves data integrity. Common normal forms include 1NF, 2NF, 3NF and BCNF.",

            "SQL JOIN combines rows from two or more tables based on a related column. Common joins include INNER JOIN, LEFT JOIN, RIGHT JOIN and FULL JOIN.",

            # Operating Systems
            "An operating system manages computer hardware and software resources and provides services to applications.",

            "A process is a program currently being executed, while a thread is the smallest unit of execution within a process.",

            "Deadlock occurs when processes wait indefinitely for resources held by each other.",

            "The four necessary conditions for deadlock are mutual exclusion, hold and wait, no preemption and circular wait.",

            # Computer Networks
            "The OSI model has seven layers: Physical, Data Link, Network, Transport, Session, Presentation and Application.",

            "TCP is connection-oriented and provides reliable data delivery, while UDP is connectionless and faster but does not guarantee delivery.",

            "An IP address uniquely identifies a device on a network.",

            "HTTP typically uses port 80 and HTTPS typically uses port 443.",

            # Python
            "Python is a high-level interpreted programming language known for simple syntax and readability.",

            "A Python list is mutable, while a tuple is immutable.",

            "A Python dictionary stores data in key-value pairs.",

            # C++
            "C++ is a compiled general-purpose programming language that supports procedural and object-oriented programming.",

            "A pointer in C++ stores the memory address of another variable.",

            "A constructor is a special class function automatically called when an object is created.",

            # Machine Learning
            "Machine learning allows computers to learn patterns from data without being explicitly programmed for every task.",

            "Supervised learning uses labeled training data and includes classification and regression.",

            "Classification predicts discrete categories, while regression predicts continuous numerical values.",

            "Overfitting happens when a machine learning model performs well on training data but poorly on unseen data.",

            # HR Interview
            "When answering Tell me about yourself, briefly introduce your education, technical skills, important projects, strengths and career goals.",

            "When asked about strengths, mention genuine strengths and support them with a short example.",

            "When asked about weaknesses, mention a real but manageable weakness and explain the steps you are taking to improve it.",

            "The STAR method stands for Situation, Task, Action and Result and is useful for answering behavioral interview questions.",

            # Resume
            "A strong fresher resume should contain contact information, professional summary, education, technical skills, projects, internships, certifications and achievements.",

            "Resume project descriptions should explain the problem, technologies used, personal contribution and measurable outcome.",

            # Project Interview
            "When explaining a project in an interview, describe the problem statement, objective, technology stack, architecture, your contribution, challenges and results.",

            "Interviewers commonly ask why you selected specific technologies, what challenges you faced and what improvements you would make in the future.",

            # Aptitude
            "Percentage is calculated as part divided by whole multiplied by 100.",

            "Speed equals distance divided by time.",

            "Simple interest is calculated using principal multiplied by rate multiplied by time divided by 100.",

            # Placement Strategy
            "A strong placement preparation strategy should include DSA practice, aptitude, core CS subjects, projects, resume preparation, mock interviews and communication skills.",

            "Before a technical interview, revise DSA, OOP, DBMS, operating systems, computer networks, SQL and projects mentioned in your resume."
        ]

        with open(dataset_path, 'w', encoding='utf-8') as file:

            for item in placement_data:
                file.write(item + "\n")


    with open(dataset_path, 'r', encoding='utf-8') as file:
        dataset = file.readlines()


    vector_db = []


    status_text = st.empty()
    progress_bar = st.progress(0)


    for i, chunk in enumerate(dataset):

        chunk = chunk.strip()

        if not chunk:
            continue


        status_text.text(
            f"Building knowledge base: {i + 1}/{len(dataset)}"
        )


        try:

            embedding = ollama.embed(
                model=EMBEDDING_MODEL,
                input=chunk
            )['embeddings'][0]


            vector_db.append(
                (chunk, embedding)
            )


        except Exception as e:

            st.error(
                f"Error connecting to Ollama: {e}"
            )

            return []


        progress_bar.progress(
            (i + 1) / len(dataset)
        )


    status_text.empty()
    progress_bar.empty()


    return vector_db


# Initialize database
with st.spinner(
    "Initializing Placement Knowledge Base..."
):

    VECTOR_DB = initialize_vector_db()


# ---------------------------------------------------------
# 2. HELPER FUNCTIONS
# Same format as original code
# ---------------------------------------------------------

def cosine_similarity(a, b):

    dot_product = sum(
        [x * y for x, y in zip(a, b)]
    )

    norm_a = sum(
        [x ** 2 for x in a]
    ) ** 0.5

    norm_b = sum(
        [x ** 2 for x in b]
    ) ** 0.5


    if norm_a * norm_b == 0:
        return 0


    return dot_product / (
        norm_a * norm_b
    )


# ---------------------------------------------------------
# RETRIEVAL FUNCTION
# ---------------------------------------------------------

def retrieve(query, top_n=5):

    query_embedding = ollama.embed(
        model=EMBEDDING_MODEL,
        input=query
    )['embeddings'][0]


    similarities = []


    for chunk, embedding in VECTOR_DB:

        similarity = cosine_similarity(
            query_embedding,
            embedding
        )

        similarities.append(
            (chunk, similarity)
        )


    similarities.sort(
        key=lambda x: x[1],
        reverse=True
    )


    return similarities[:top_n]


# ---------------------------------------------------------
# 3. SESSION STATE FOR CHAT HISTORY
# ---------------------------------------------------------

if "messages" not in st.session_state:

    st.session_state.messages = []


if "selected_question" not in st.session_state:

    st.session_state.selected_question = ""


# ---------------------------------------------------------
# 4. SIDEBAR
# ---------------------------------------------------------

with st.sidebar:

    st.markdown("## 🎯 Placement AI")

    st.markdown(
        """
        <div class="status-online">
            ● Ollama AI System Ready
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")


    st.subheader("📚 Knowledge Base")

    if VECTOR_DB:

        st.success(
            f"{len(VECTOR_DB)} knowledge chunks loaded"
        )

    else:

        st.error(
            "Knowledge base unavailable"
        )


    st.markdown("---")


    st.subheader("🧠 AI Models")

    st.caption("Language Model")

    st.code(
        "Llama 3.2 1B Instruct",
        language=None
    )


    st.caption("Embedding Model")

    st.code(
        "BGE Base English v1.5",
        language=None
    )


    st.markdown("---")


    st.subheader("🔍 Retrieved Context")

    context_placeholder = st.empty()

    context_placeholder.info(
        "Ask a question to see the most relevant knowledge retrieved by the RAG system."
    )


    st.markdown("---")


    if st.button(
        "🗑️ Clear Conversation",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.rerun()


# ---------------------------------------------------------
# 5. FEATURE CARDS
# ---------------------------------------------------------

st.markdown("### What can I help you prepare for?")


col1, col2, col3, col4 = st.columns(4)


with col1:

    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">💻</div>
        <div class="feature-title">Technical Interview</div>
        <div class="feature-text">
            DSA, OOP, DBMS, OS, CN, SQL and programming concepts.
        </div>
    </div>
    """, unsafe_allow_html=True)


with col2:

    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">🧑‍💼</div>
        <div class="feature-title">HR Interview</div>
        <div class="feature-text">
            Behavioral questions, self-introduction and STAR answers.
        </div>
    </div>
    """, unsafe_allow_html=True)


with col3:

    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">📄</div>
        <div class="feature-title">Resume & Projects</div>
        <div class="feature-text">
            Prepare project explanations and resume-based questions.
        </div>
    </div>
    """, unsafe_allow_html=True)


with col4:

    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">🧠</div>
        <div class="feature-title">Aptitude</div>
        <div class="feature-text">
            Important formulas and placement preparation strategies.
        </div>
    </div>
    """, unsafe_allow_html=True)


st.markdown("<br>", unsafe_allow_html=True)


# ---------------------------------------------------------
# 6. QUICK QUESTIONS
# ---------------------------------------------------------

st.markdown("### ⚡ Quick Questions")


q1, q2, q3, q4 = st.columns(4)


with q1:

    if st.button(
        "Explain OOP pillars",
        use_container_width=True
    ):

        st.session_state.selected_question = (
            "Explain the four pillars of OOP with examples."
        )


with q2:

    if st.button(
        "Tell me about yourself",
        use_container_width=True
    ):

        st.session_state.selected_question = (
            "How should a fresher answer Tell me about yourself?"
        )


with q3:

    if st.button(
        "Explain my project",
        use_container_width=True
    ):

        st.session_state.selected_question = (
            "How should I explain my project in a technical interview?"
        )


with q4:

    if st.button(
        "7-day placement plan",
        use_container_width=True
    ):

        st.session_state.selected_question = (
            "Give me a 7-day placement preparation plan."
        )


# ---------------------------------------------------------
# 7. DISPLAY CHAT HISTORY
# ---------------------------------------------------------

st.markdown("---")

st.markdown("### 💬 Placement Assistant")


for message in st.session_state.messages:

    if message["role"] == "user":

        st.markdown(
            f"""
            <div class="user-message">
                <strong>You</strong><br><br>
                {message["content"]}
            </div>
            """,
            unsafe_allow_html=True
        )


    else:

        st.markdown(
            f"""
            <div class="assistant-message">
                <strong>🎯 Placement AI</strong><br><br>
                {message["content"]}
            </div>
            """,
            unsafe_allow_html=True
        )


# ---------------------------------------------------------
# 8. USER INPUT
# ---------------------------------------------------------

input_query = st.chat_input(
    "Ask anything about placements, interviews, DSA, projects..."
)


# Use quick question when selected
if st.session_state.selected_question:

    input_query = st.session_state.selected_question

    st.session_state.selected_question = ""


# ---------------------------------------------------------
# 9. RETRIEVAL + RESPONSE GENERATION
# Same RAG architecture as original code
# ---------------------------------------------------------

if input_query:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": input_query
        }
    )


    with st.chat_message("user"):

        st.markdown(input_query)


    # Perform retrieval
    with st.spinner(
        "Searching placement knowledge base..."
    ):

        retrieved_knowledge = retrieve(
            input_query
        )


    # Update sidebar with retrieved chunks
    with context_placeholder.container():

        for chunk, similarity in retrieved_knowledge:

            st.markdown(
                f"**Similarity Score:** `{similarity:.3f}`"
            )

            st.caption(chunk)

            st.markdown("---")


    # Construct instruction prompt
    instruction_prompt = f"""
You are Placement AI, a helpful placement preparation chatbot.

Use the following retrieved context to answer the student's question.

Explain answers clearly and in a student-friendly way.

For interview questions, provide practical answers that a fresher can use.

For technical concepts:
- Give a simple definition.
- Explain the concept.
- Give an example when useful.
- Mention interview-important points.

If the exact answer is not completely available in the retrieved context,
use the context as your primary source and clearly avoid inventing false facts.

Retrieved Context:

{chr(10).join(
    [f'- {chunk}' for chunk, similarity in retrieved_knowledge]
)}
"""


    # Display assistant response
    with st.chat_message(
        "assistant",
        avatar="🎯"
    ):

        response_placeholder = st.empty()

        full_response = ""


        try:

            stream = ollama.chat(

                model=LANGUAGE_MODEL,

                messages=[

                    {
                        'role': 'system',
                        'content': instruction_prompt
                    },

                    {
                        'role': 'user',
                        'content': input_query
                    }

                ],

                stream=True,

                options={
                    "num_predict": 350,
                    "temperature": 0.5
                }
            )


            # Streaming response
            for chunk in stream:

                token = chunk['message']['content']

                full_response += token

                response_placeholder.markdown(
                    full_response + "▌"
                )


            response_placeholder.markdown(
                full_response
            )


        except Exception as e:

            full_response = (
                f"Unable to generate response. "
                f"Please check whether Ollama is running.\n\n"
                f"Error: {e}"
            )

            st.error(full_response)


    # Save assistant response
    st.session_state.messages.append(

        {
            "role": "assistant",
            "content": full_response
        }

    )