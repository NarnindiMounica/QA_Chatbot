import os
import streamlit as st

from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


from dotenv import load_dotenv
load_dotenv()

#Langsmith Tracking
os.environ['LANGCHAIN_API_KEY'] = os.getenv("LANGCHAIN_API_KEY")
os.environ['LANGCHAIN_TRACING_V2']="true"
os.environ['LNAGCHAIN_PROJECT']="QA Chatbot using Ollama"

#function to get response from llm
def generate_response(question, model_type, temperature, max_tokens):

    prompt= ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant, please respond to user queries"),
    ("user", "question:{question}")])

    
    model = OllamaLLM(model=model_type)
    parser = StrOutputParser()

    chain = prompt | model | parser
    response=chain.invoke({"question": question})
    return response

# Ttile to display
st.title("QA Chatbot Using Ollama")

#Options to select
with st.sidebar:
    model_type=st.selectbox("select your ollama model", ['gemma:2b', 'llama2:latest'])
    temperature=st.slider("temperature", min_value=0.0, max_value=1.0, value=0.2)
    max_tokens=st.slider("max_tokens", min_value=50, max_value=500, value=100)

question=st.text_input("Please enter your query here..") 

if question:

    output=generate_response(question=question, model_type=model_type, temperature=temperature, max_tokens=max_tokens)
    st.write(output)



    