import os
import requests
import streamlit as st
from typing import Annotated, TypedDict
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

# 1. Page Configuration
st.set_page_config(
    page_title="APEPDCL AI Assistant",
    page_icon="⚡",
    layout="centered"
)
# st.title("⚡APEPDCL Consumer Assistance")
st.caption("Ask general electricity questions, or look up User & Consumer details.")

# 2. Set Groq API Key & Backend URL
# Note: Replace BASE_URL with the ngrok tunnel pointing to your local port 5000 API
os.environ["GROQ_API_KEY"] = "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"
BASE_URL = "https://mutilator-darwinism-uncheck.ngrok-free.dev/userDetails"  # Change to your port 5000 ngrok URL

# 3. Define API Tools
@tool
def get_user_details(userid: str, password: str) -> str:
    """
    Fetch user details from the backend API.
    Requires both 'userid' and 'password'.
    """
    try:
        response = requests.post(
            f"{BASE_URL}/userDetails",
            json={"vUserName": userid, "vPassWord": password},
            timeout=15
        )
        response.raise_for_status()
        return str(response.json())
    except Exception as e:
        return f"API Error fetching user details: {str(e)}"

@tool
def get_consumer_details(service_number: str, receipt_number: str) -> str:
    """
    Fetch electricity consumer details from the backend API.
    Requires both 'service_number' and 'receipt_number'.
    """
    try:
        response = requests.post(
            f"{BASE_URL}/consumerDetails",
            json={
                "serviceNumber": service_number,
                "receiptNumber": receipt_number
            },
            timeout=15
        )
        response.raise_for_status()
        return str(response.json())
    except Exception as e:
        return f"API Error fetching consumer details: {str(e)}"

tools = [get_user_details, get_consumer_details]

# 4. System Prompt
SYSTEM_PROMPT = """You are a helpful, polite, and friendly Electricity Consumer Assistance Agent for APEPDCL.

Your capabilities:
1. **Casual Chat:** Engage naturally and warmly in everyday greetings or general electricity-related questions.
2. **User Details Lookup:** When a user wants to check user/staff details, you MUST have BOTH their **User ID** and **Password** before calling `get_user_details`. If either is missing, politely ask for the missing information.
3. **Consumer Details Lookup:** When a user wants to check electricity consumer or payment details, you MUST have BOTH their **Service Number** and **Receipt Number** before calling `get_consumer_details`. If either is missing, politely ask for the missing information.

Never guess or make up credentials, service numbers, or receipt numbers. Present API responses clearly and concisely."""

# 5. Build & Cache the LangGraph Agent
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]

@st.cache_resource
def build_agent():
    llm = ChatGroq(
        # model="llama-3.3-70b-versatile",
        model="openai/gpt-oss-120b",
        temperature=0.3
    )
    llm_with_tools = llm.bind_tools(tools)

    def chatbot_node(state: AgentState):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    graph_builder = StateGraph(AgentState)
    graph_builder.add_node("chatbot", chatbot_node)
    graph_builder.add_node("tools", ToolNode(tools))

    graph_builder.add_edge(START, "chatbot")
    graph_builder.add_conditional_edges("chatbot", tools_condition)
    graph_builder.add_edge("tools", "chatbot")

    return graph_builder.compile()

agent = build_agent()

# 6. Initialize Streamlit Session History
if "messages" not in st.session_state:
    st.session_state.messages = [
        AIMessage(content="Hello! I am your APEPDCL Consumer Assistance Agent. How can I help you today?")
    ]

# 7. Render Existing Chat Messages
for msg in st.session_state.messages:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.markdown(msg.content)
    elif isinstance(msg, AIMessage) and msg.content:
        with st.chat_message("assistant"):
            st.markdown(msg.content)

# 8. Handle New User Input
if prompt := st.chat_input("Type your message (e.g., Check consumer details)..."):
    # Display & save user message
    st.session_state.messages.append(HumanMessage(content=prompt))
    with st.chat_message("user"):
        st.markdown(prompt)

    # Invoke LangGraph agent and display response
    with st.chat_message("assistant"):
        with st.spinner("Processing..."):
            result = agent.invoke({"messages": st.session_state.messages})
            st.session_state.messages = result["messages"]
            reply = st.session_state.messages[-1].content
            st.markdown(reply)
