# PlaceMate AI — College Placement Assistant

A local chatbot that helps students with:
- ATS-friendly resumes
- Aptitude preparation
- Coding and DSA roadmaps
- OOP, DBMS, OS and Computer Networks
- Project explanation
- Technical and HR interviews
- Daily and weekly preparation plans

## 1. Install Ollama
Download and install Ollama, then open PowerShell:

```powershell
ollama pull llama3.2:3b
```

Test it:

```powershell
ollama run llama3.2:3b
```

You can exit the model using `Ctrl + D` or `/bye`.

## 2. Open the project folder

```powershell
cd C:\Users\bharathreddy\Downloads\placement_chatbot
```

## 3. Create and activate environment using uv

```powershell
uv venv
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

## 4. Run the app

```powershell
uv run streamlit run app.py
```

The browser normally opens automatically. Otherwise, open the local URL shown in PowerShell.

## Common fixes

### `Failed to spawn: streamlit`
Install requirements first:

```powershell
uv pip install -r requirements.txt
```

### Ollama model not found

```powershell
ollama pull llama3.2:3b
```

### Ollama connection error
Open Ollama from the Start menu, or run:

```powershell
ollama serve
```

### Laptop is slow
Use the smaller model:

```powershell
ollama pull llama3.2:1b
```

Then enter `llama3.2:1b` in the app sidebar.

## Presentation explanation

**Problem:** Students search multiple sources for resume, aptitude, coding and interview preparation.

**Solution:** PlaceMate AI provides domain-specific placement guidance through one conversational interface.

**Architecture:** Streamlit collects user questions, a placement-focused system prompt provides domain knowledge, Ollama runs the local LLM, and the response is displayed in a chat interface.

**Advantages:** No API key, local privacy, simple UI, quick answers and an offline fallback for common topics.
