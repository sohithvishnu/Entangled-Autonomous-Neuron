EAN Neuron Streamlit Prototype
===============================

Files created:
- ean_neuron.py         (neuron implementation with optional Ollama integration)
- app.py                (Streamlit GUI application)
- requirements.txt      (Python dependencies)
- README.txt            (this file)

How to run (local):
1) Create a virtual environment and install dependencies:
   python -m venv venv
   source venv/bin/activate   # or venv\\Scripts\\activate on Windows
   pip install -r /mnt/data/requirements.txt

2) (Optional) Install & run Ollama with Llama 3.2 locally if you want LLM-based extraction.
   - Follow Ollama docs: https://ollama.ai
   - Start Ollama daemon and ensure model name matches the code (default 'llama3-2' in ean_neuron.py).
   - Set OLLAMA_HOST env var if running on a different host/port, or check the sidebar in the Streamlit app.

3) Run the Streamlit app:
   streamlit run /mnt/data/app.py

Notes:
- The prototype falls back to a deterministic heuristic extractor when Ollama is not enabled.
- The graph visualization uses pyvis and is embedded as HTML inside Streamlit.
- Edit ean_neuron.EAN_Neuron.llm_extract() to match the exact Ollama API response shape if needed.

Security & privacy:
- When connecting to local LLMs, ensure models are trusted and do not expose sensitive data.
- This demo stores ephemeral JSON traces in-memory only; extend persistence as needed.

If you want, I can:
- Add a save/load graph button (persist graph to JSON on disk).
- Add image handling and low-level feature memory for visual neurons.
- Harden Ollama parsing for different response formats and chain-of-thought prompts.
'''