import os
import json
import streamlit as st
import pandas as pd
from src.prompt_evaluator import PromptEvaluator
from src.llm_clients import OpenAIClient, AnthropicClient

st.set_page_config(page_title="LLM Prompt Evaluation", layout="wide")

st.title("LLM Prompt Evaluation Dashboard")

st.sidebar.header("Configuration")
openai_api_key = st.sidebar.text_input("OpenAI API Key", value=os.getenv("OPENAI_API_KEY"), type="password")
anthropic_api_key = st.sidebar.text_input("Anthropic API Key", value=os.getenv("ANTHROPIC_API_KEY"), type="password")

models = st.sidebar.multiselect(
    "Select models",
    ["openai:gpt-4o-mini", "openai:gpt-4.1", "anthropic:claude-3.5", "anthropic:claude-2"],
    default=["openai:gpt-4o-mini", "anthropic:claude-3.5"],
)

prompt_templates = st.sidebar.multiselect(
    "Select prompt templates",
    ["direct_instruction", "few_shot", "question_answer"],
    default=["direct_instruction", "few_shot"],
)

run_button = st.sidebar.button("Run Evaluation")

with open("data/test_prompts.json", "r", encoding="utf-8") as f:
    tests = json.load(f)

with open("data/prompt_templates.json", "r", encoding="utf-8") as f:
    templates = json.load(f)

st.sidebar.markdown("---")
st.sidebar.markdown("### Notes")
st.sidebar.write("Make sure API keys are valid before running the evaluation.")

if run_button:
    if not openai_api_key and not anthropic_api_key:
        st.error("Provide at least one API key to run model evaluations.")
    else:
        client_map = {}
        if openai_api_key:
            client_map["openai"] = OpenAIClient(api_key=openai_api_key)
        if anthropic_api_key:
            client_map["anthropic"] = AnthropicClient(api_key=anthropic_api_key)

        evaluator = PromptEvaluator(client_map=client_map)
        results = evaluator.evaluate_suite(tests=tests, templates=templates, selected_models=models, selected_templates=prompt_templates)
        df = pd.DataFrame(results)

        st.subheader("Evaluation Results")
        st.dataframe(df)

        if not df.empty:
            summary = df.groupby(["model", "template"]).mean()[["accuracy", "relevance", "hallucination"]].reset_index()
            st.subheader("Average Scores by Model + Prompt Template")
            st.dataframe(summary)

            st.subheader("Winning Prompt Strategy")
            best = summary.assign(total_score=lambda d: d["accuracy"] + d["relevance"] - d["hallucination"]).sort_values("total_score", ascending=False).head(5)
            st.table(best)

            st.bar_chart(summary.set_index(["model", "template"])[["accuracy", "relevance", "hallucination"]])

        st.success("Evaluation completed.")
else:
    st.info("Use the sidebar controls and press 'Run Evaluation' to compare prompt templates.")
