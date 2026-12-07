import os
import sys
import traceback
import streamlit as st

# Import root_agent
try:
    from PRODUCT_AGENT.agent import root_agent
except ModuleNotFoundError:
    file_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(file_dir, os.pardir))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    try:
        from PRODUCT_AGENT.agent import root_agent
    except Exception:
        from agent import root_agent

# Import SafeAgentWrapper
from safe_agent import SafeAgentWrapper

# Wrap the agent
safe_agent = SafeAgentWrapper(root_agent)

# Streamlit UI setup
st.set_page_config(page_title="Food Health Assistant", page_icon="🥗", layout="wide")
st.title("🥗 Food Health Assistant")
st.caption("Google ADK agent with sub-agents for product research, NOVA, health scoring, and alternatives.")

show_debug = st.sidebar.checkbox("Show debug events", value=False)

prompt = st.text_area(
    "Ask about food products (analyze, compare, score, alternatives, ingredient deep-dive):",
    height=140,
    placeholder="e.g., Compare Weet-Bix vs. Coco Pops for healthiness and NOVA classification.",
)

# ---------------------------------
# Run the agent synchronously
# ---------------------------------
if st.button("Run") and prompt.strip():
    try:
        st.info("Running agent...")
        # Run the wrapped agent
        result = safe_agent(prompt)

        # ---------------------------
        # Display results safely
        # ---------------------------
        if isinstance(result, dict):
            text = result.get("text") or result.get("content") or result.get("message")
            st.success("Done")
            st.markdown("---")
            st.subheader("Output")
            st.write(text)
            with st.expander("Full result", expanded=False):
                st.json(result)

        elif result is None:
            st.warning("Agent returned no output.")

        else:
            # Any other object: just print
            st.success("Done")
            st.markdown("---")
            st.subheader("Output (object)")
            st.write(result)

    except Exception as e:
        st.error(f"Error running agent: {e}")
        if show_debug:
            st.exception(e)
            st.code("".join(traceback.format_exc()), language="text")

st.markdown("---")
st.caption("Run from project root:  `python -m streamlit run PRODUCT_AGENT/streamlit_app.py`")
