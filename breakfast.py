from dotenv import load_dotenv
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
import pydantic
import streamlit as st

load_dotenv()


class BreakfastIdea(pydantic.BaseModel):
    title: str = pydantic.Field(description="Short name of the breakfast")
    prep_time: str = pydantic.Field(
        description="Estimated prep and cook time, e.g. '10 min'"
    )
    steps: str = pydantic.Field(description="Concise preparation steps")
    protein_note: str = pydantic.Field(
        description="Approximate protein estimate"
    )


class BreakfastPlan(pydantic.BaseModel):
    ideas: list[BreakfastIdea] = pydantic.Field(
        description="List of breakfast ideas matching the request"
    )


@st.cache_resource
def get_chain():
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a practical breakfast coach. Suggest concise, realistic "
            "ideas and respect any earlier preferences or edits in the "
            "conversation.",
        ),
        MessagesPlaceholder("history"),
        ("human", "{request}"),
    ])
    # Keep the working model ID from your CLI build
    llm = ChatOpenAI(model="gpt-6-luna")
    return prompt | llm.with_structured_output(BreakfastPlan)


def format_plan_for_history(plan: BreakfastPlan) -> str:
    return "\n".join(
        f"- {idea.title} ({idea.prep_time}, {idea.protein_note}): {idea.steps}"
        for idea in plan.ideas
    )


def render_plan(plan: BreakfastPlan) -> None:
    for i, idea in enumerate(plan.ideas, start=1):
        with st.container(border=True):
            st.markdown(f"**{i}. {idea.title}** · `{idea.prep_time}`")
            st.caption(idea.protein_note)
            st.write(idea.steps)


def main() -> None:
    st.set_page_config(page_title="Breakfast Coach", page_icon="🍳")
    st.title("🍳 Breakfast Coach")
    st.caption("LangChain LCEL + Structured Output + Streamlit Memory")

    if "history" not in st.session_state:
        st.session_state.history = InMemoryChatMessageHistory()
    if "plans" not in st.session_state:
        # Parallel list of BreakfastPlan objects aligned with AI turns
        st.session_state.plans = []

    with st.sidebar:
        st.header("Initial Preferences")
        count = st.number_input("How many ideas?", min_value=1, max_value=6, value=3)
        ingredients = st.text_input("Ingredients", value="eggs, oats, and bananas")
        diet = st.text_input("Dietary note", value="high-protein, under 15 minutes")

        if st.button("Reset Conversation", use_container_width=True):
            st.session_state.history.clear()
            st.session_state.plans.clear()
            st.rerun()

    # Replay prior conversation turns
    ai_idx = 0
    for msg in st.session_state.history.messages:
        if msg.type == "human":
            with st.chat_message("user"):
                st.write(msg.content)
        elif msg.type == "ai":
            with st.chat_message("assistant"):
                if ai_idx < len(st.session_state.plans):
                    render_plan(st.session_state.plans[ai_idx])
                    ai_idx += 1
                else:
                    st.write(msg.content)

    prompt_placeholder = (
        "Ask for breakfast ideas..."
        if not st.session_state.history.messages
        else "Follow-up tweak (e.g., make #1 vegan)..."
    )
    user_input = st.chat_input(prompt_placeholder)

    if user_input:
        request = (
            f"Give me {count} quick breakfast ideas using {ingredients} "
            f"(dietary note: {diet}). Also note: {user_input}"
            if not st.session_state.history.messages
            else user_input
        )

        with st.chat_message("user"):
            st.write(user_input)

        chain = get_chain()
        with st.chat_message("assistant"):
            with st.spinner("Planning breakfast..."):
                plan: BreakfastPlan = chain.invoke({
                    "history": st.session_state.history.messages,
                    "request": request,
                })
            render_plan(plan)

        st.session_state.history.add_user_message(user_input)
        st.session_state.history.add_ai_message(format_plan_for_history(plan))
        st.session_state.plans.append(plan)

    if not st.session_state.history.messages:
        st.info(
            "Set your preferences in the sidebar, then type a message below "
            "(even just `go`) to generate your first plan."
        )


if __name__ == "__main__":
    main()