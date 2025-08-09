import streamlit as st
import os, json, time
from ean import EAN_Neuron
import networkx as nx
from pyvis.network import Network
import tempfile, pathlib
import streamlit.components.v1 as components

st.set_page_config(layout="wide", page_title="EAN Neuron Demo")

st.title("Entangled Autonomous Neuron (EAN) — Streamlit GUI Prototype")
st.markdown("Prototype demo: enter conversational text, observe memory graph, episodic memory, and reasoning traces. Optional Ollama integration (local) supported.")

# Sidebar controls
with st.sidebar:
    st.header("Settings")
    use_ollama = st.checkbox("Use Ollama (local)", value=False)
    mem_slots = st.slider("Episodic memory slots", min_value=32, max_value=1024, value=256, step=32)
    st.markdown("Ollama host (if using):")
    ollama_host = st.text_input("OLLAMA_HOST", value=os.environ.get("OLLAMA_HOST","http://localhost:11434"))
    if use_ollama:
        st.markdown("Ensure Ollama is running locally and the model name used in the code matches your installed model.")

# instantiate neuron (session state)
if 'neuron' not in st.session_state or st.session_state.get('mem_slots')!=mem_slots or st.session_state.get('use_ollama')!=use_ollama:
    st.session_state['neuron'] = EAN_Neuron(id='ean-ui', embed_dim=64, mem_slots=mem_slots, use_ollama=use_ollama, ollama_host=ollama_host)
    st.session_state['mem_slots'] = mem_slots
    st.session_state['use_ollama'] = use_ollama

neuron = st.session_state['neuron']

# Input box
st.subheader("Input / Conversation")
input_text = st.text_area("Enter text (one or more sentences).", height=120)
col1, col2 = st.columns([2,1])
with col1:
    if st.button("Process"):
        if input_text.strip()=="":
            st.warning("Enter some text first.")
        else:
            trace = neuron.step(input_text, verbose=False)
            st.success("Processed. See outputs below.")
            st.session_state['last_trace'] = trace
with col2:
    if st.button("Reset Neuron"):
        st.session_state.clear()
        st.experimental_rerun()

# Show last trace
if 'last_trace' in st.session_state:
    st.subheader("Last Thought Trace")
    st.json(st.session_state['last_trace'])

# Show graph interactive visualization using pyvis
st.subheader("Memory Graph (interactive)")
try:
    G = neuron.graph.to_networkx()
    if G is None:
        st.info("Install networkx + pyvis to enable interactive graph view.")
    else:
        net = Network(height="600px", width="100%", notebook=False, directed=True)
        # add nodes with labels
        for n, d in G.nodes(data=True):
            label = d.get('label') or n
            title = json.dumps(d, indent=2, default=str)
            net.add_node(n, label=label, title=title)
        for u,v,data in G.edges(data=True):
            rel = data.get('rel') or ""
            net.add_edge(u, v, title=str(rel))
        # generate to temp HTML and render
        tmpdir = tempfile.gettempdir()
        path = pathlib.Path(tmpdir) / "ean_graph.html"
        net.write_html(str(path))  # Write HTML without trying to open browser
        with open(path, 'r', encoding='utf-8') as HtmlFile:
            components_html = HtmlFile.read()
        components.html(components_html, height=620, scrolling=True)
except Exception as e:
    st.error(f"Graph visualization failed: {e}")

# Episodic memory table
st.subheader("Episodic Memory (recent slots)")
mem_recent = neuron.summarize_recent(k=10)['mem_recent']
for i,m in enumerate(mem_recent):
    st.markdown(f"**Slot {i}** (tag={m['tag']}) — {m['val']}")

# History traces
st.subheader("All Traces (last 10)")
traces = neuron.explain(last_n=10)
for t in traces:
    st.markdown(f"**Step {t['step']}** — Input: {t['input']} — Actions:")
    st.json(t['actions'])

st.markdown('---')
st.markdown('Prototype created by Sohithvishnusai — edit code to integrate your LLM endpoints or extend neuron internals.')