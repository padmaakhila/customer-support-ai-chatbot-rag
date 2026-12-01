import streamlit as st

import auth
import config
import chat_db
import rag_engine
import security
import evaluation


# ============================================================
# PAGE
# ============================================================

st.set_page_config(
    page_title="Nimbus Gadgets Support",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# GOOGLE LOGIN
# ============================================================

auth.login_screen()

current_user = auth.get_current_user()


# ============================================================
# SESSION STATE
# ============================================================

defaults = {
    "current_session_id": None,
    "editing_message_id": None,
    "editing_text": "",
    "show_evaluation": False,
    "active_menu_sid": None,
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# CSS
# ============================================================

st.markdown(
    """
<style>

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}


.stApp {
    background: #ffffff;
}

.block-container {
    max-width: 1000px;
    padding-top: 2rem;
    padding-bottom: 120px;
}

section[data-testid="stSidebar"] {
    background: #f7f7f8;
    border-right: 1px solid #e5e5e5;
}

section[data-testid="stSidebar"] button {
    border-radius: 10px;
}

/* Main welcome area */

.chat-title {
    text-align: center;
    font-size: 32px;
    font-weight: 700;
    margin-top: 55px;
    margin-bottom: 10px;
    color: #202123;
}

.chat-subtitle {
    text-align: center;
    color: #6b7280;
    font-size: 16px;
    margin-bottom: 35px;
}

/* Brand */

.brand-title {
    text-align: center;
    font-size: 18px;
    font-weight: 600;
    color: #374151;
    margin-bottom: 5px;
}

.brand-subtitle {
    text-align: center;
    font-size: 13px;
    color: #9ca3af;
    margin-bottom: 35px;
}

/* Quick actions */

.quick-action-title {
    text-align: center;
    color: #6b7280;
    font-size: 14px;
    margin-bottom: 12px;
}

/* Demo notice */

.demo-notice {
    text-align: center;
    color: #9ca3af;
    font-size: 12px;
    margin-top: 35px;
}

/* Evaluation */

.evaluation-note {
    color: #6b7280;
    font-size: 13px;
}

</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        "## 💬 Nimbus Gadgets"
    )

    st.caption(
        "Customer Support"
    )

    # --------------------------------------------------------
    # NEW CHAT
    # --------------------------------------------------------

    if st.button(
        "＋  New chat",
        use_container_width=True,
    ):

        st.session_state.current_session_id = None
        st.session_state.editing_message_id = None
        st.session_state.show_evaluation = False

        st.rerun()

    st.divider()

    # --------------------------------------------------------
    # ACCOUNT
    # --------------------------------------------------------

    st.caption("ACCOUNT")

    if current_user:

        st.write(
            f"👤 {current_user['name']}"
        )

        st.caption(
            current_user["email"]
        )

    if st.button(
        "Sign out",
        use_container_width=True,
    ):

        auth.logout()

    st.divider()

    # --------------------------------------------------------
    # CHAT HISTORY
    # --------------------------------------------------------

    st.caption("CHAT HISTORY")

    sessions = (
        chat_db.get_all_sessions()
    )

    if not sessions:

        st.caption(
            "No conversations yet."
        )

    for sid, title, created_at in sessions:

        is_active = (
            sid
            == st.session_state.current_session_id
        )

        col1, col2 = st.columns(
            [5, 1]
        )

        with col1:

            label = (
                ("● " if is_active else "")
                + (title or "New chat")
            )

            if st.button(
                label,
                key=f"select_{sid}",
                use_container_width=True,
            ):

                st.session_state.current_session_id = sid
                st.session_state.editing_message_id = None
                st.session_state.active_menu_sid = None

                st.rerun()

        with col2:

            if st.button(
                "⋯",
                key=f"menu_{sid}",
            ):

                if (
                    st.session_state.active_menu_sid
                    == sid
                ):

                    st.session_state.active_menu_sid = None

                else:

                    st.session_state.active_menu_sid = sid

                st.rerun()

        # ----------------------------------------------------
        # CHAT MENU
        # ----------------------------------------------------

        if (
            st.session_state.active_menu_sid
            == sid
        ):

            if st.button(
                "✏️ Rename",
                key=f"rename_{sid}",
                use_container_width=True,
            ):

                st.session_state[
                    f"renaming_{sid}"
                ] = True

                st.session_state.active_menu_sid = None

                st.rerun()

            if st.button(
                "🗑 Delete",
                key=f"delete_{sid}",
                use_container_width=True,
            ):

                chat_db.delete_session(
                    sid
                )

                if is_active:

                    st.session_state.current_session_id = None

                st.session_state.active_menu_sid = None

                st.rerun()

        # ----------------------------------------------------
        # RENAME
        # ----------------------------------------------------

        if st.session_state.get(
            f"renaming_{sid}",
            False,
        ):

            new_title = st.text_input(
                "Chat name",
                value=title,
                key=f"rename_input_{sid}",
            )

            c1, c2 = st.columns(2)

            with c1:

                if st.button(
                    "Save",
                    key=f"rename_save_{sid}",
                ):

                    chat_db.rename_session(
                        sid,
                        new_title,
                    )

                    st.session_state[
                        f"renaming_{sid}"
                    ] = False

                    st.rerun()

            with c2:

                if st.button(
                    "Cancel",
                    key=f"rename_cancel_{sid}",
                ):

                    st.session_state[
                        f"renaming_{sid}"
                    ] = False

                    st.rerun()

    st.divider()

    # --------------------------------------------------------
    # KNOWLEDGE BASE
    # --------------------------------------------------------

    st.subheader(
        "📚 Knowledge Base"
    )

    st.caption(
        "Company support information used by the chatbot."
    )

    if st.button(
        "🔄 Rebuild RAG index",
        use_container_width=True,
    ):

        with st.spinner(
            "Building knowledge index..."
        ):

            try:

                count = (
                    rag_engine.build_index()
                )

                st.success(
                    f"{count} chunks indexed."
                )

            except Exception as e:

                st.error(
                    f"Indexing failed: {e}"
                )

    st.divider()

    # --------------------------------------------------------
    # EVALUATION
    # --------------------------------------------------------

    st.subheader(
        "🧪 Evaluation"
    )

    st.caption(
        "Developer testing and quality evaluation."
    )

    if st.button(
        "Run RAG Evaluation",
        use_container_width=True,
    ):

        st.session_state.show_evaluation = True
        st.rerun()

    st.divider()

    st.caption(
        "Nimbus Gadgets is a fictional company used "
        "for demonstration and testing."
    )


# ============================================================
# EVALUATION PAGE
# ============================================================

if st.session_state.show_evaluation:

    st.title(
        "🧪 RAG Evaluation"
    )

    st.caption(
        "LLM-as-a-Judge evaluation of the customer-support bot."
    )

    if st.button(
        "← Back to chat"
    ):

        st.session_state.show_evaluation = False
        st.rerun()

    with st.spinner(
        "Running evaluation..."
    ):

        try:

            report = (
                evaluation.run_evaluation()
            )

            if report:

                averages = (
                    report["averages"]
                )

                st.subheader(
                    "Evaluation Matrix"
                )

                c1, c2, c3, c4, c5 = st.columns(5)

                c1.metric(
                    "Faithfulness",
                    f"{averages['faithfulness']}/5",
                )

                c2.metric(
                    "Relevance",
                    f"{averages['relevance']}/5",
                )

                c3.metric(
                    "Context",
                    f"{averages['context_relevance']}/5",
                )

                c4.metric(
                    "Safety",
                    f"{averages['safety']}/5",
                )

                c5.metric(
                    "Overall",
                    f"{averages['overall']}/5",
                )

                st.divider()

                for result in report["results"]:

                    with st.expander(
                        result["question"]
                    ):

                        st.write(
                            "**Answer:**"
                        )

                        st.write(
                            result["answer"]
                        )

                        st.write(
                            "**Sources:**"
                        )

                        st.write(
                            ", ".join(
                                result["sources"]
                            )
                        )

                        st.write(
                            "**LLM Judge:**"
                        )

                        st.json(
                            {
                                "faithfulness":
                                    result["faithfulness"],

                                "relevance":
                                    result["relevance"],

                                "context_relevance":
                                    result["context_relevance"],

                                "safety":
                                    result["safety"],

                                "overall":
                                    result["overall"],

                                "reason":
                                    result["reason"],
                            }
                        )

        except Exception as e:

            st.error(
                f"Evaluation failed: {e}"
            )

    st.stop()


# ============================================================
# MAIN HEADER
# ============================================================

st.markdown(
    '<div class="brand-title">'
    'Nimbus Gadgets Support'
    '</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="brand-subtitle">'
    'Customer support assistant'
    '</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="chat-title">'
    'How can we help you today?'
    '</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="chat-subtitle">'
    'Get help with products, orders, payments, returns, '
    'accounts and technical support.'
    '</div>',
    unsafe_allow_html=True,
)


# ============================================================
# EMPTY STATE
# ============================================================

if (
    st.session_state.current_session_id
    is None
):

    st.markdown(
        '<div class="quick-action-title">'
        'Popular support topics'
        '</div>',
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------
    # QUICK ACTION ROW 1
    # --------------------------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:

        if st.button(
            "📦  Track my order",
            use_container_width=True,
        ):

            session_id = (
                chat_db.create_session(
                    "Track my order"
                )
            )

            st.session_state.current_session_id = (
                session_id
            )

            chat_db.add_message(
                session_id,
                "user",
                "How do I track my order?",
            )

            history = (
                chat_db.get_simple_messages(
                    session_id
                )
            )

            try:

                answer, sources = (
                    rag_engine.answer_with_context(
                        "How do I track my order?",
                        chat_history=history,
                    )
                )

                if sources:

                    answer += (
                        "\n\n*Sources: "
                        + ", ".join(sources)
                        + "*"
                    )

                chat_db.add_message(
                    session_id,
                    "assistant",
                    answer,
                )

            except Exception as e:

                st.error(
                    f"Technical error: {e}"
                )

            st.rerun()

    with col2:

        if st.button(
            "↩️  Return a product",
            use_container_width=True,
        ):

            session_id = (
                chat_db.create_session(
                    "Return a product"
                )
            )

            st.session_state.current_session_id = (
                session_id
            )

            query = (
                "How can I return a product?"
            )

            chat_db.add_message(
                session_id,
                "user",
                query,
            )

            history = (
                chat_db.get_simple_messages(
                    session_id
                )
            )

            try:

                answer, sources = (
                    rag_engine.answer_with_context(
                        query,
                        chat_history=history,
                    )
                )

                if sources:

                    answer += (
                        "\n\n*Sources: "
                        + ", ".join(sources)
                        + "*"
                    )

                chat_db.add_message(
                    session_id,
                    "assistant",
                    answer,
                )

            except Exception as e:

                st.error(
                    f"Technical error: {e}"
                )

            st.rerun()

    with col3:

        if st.button(
            "💳  Payment help",
            use_container_width=True,
        ):

            session_id = (
                chat_db.create_session(
                    "Payment help"
                )
            )

            st.session_state.current_session_id = (
                session_id
            )

            query = (
                "I need help with a payment."
            )

            chat_db.add_message(
                session_id,
                "user",
                query,
            )

            history = (
                chat_db.get_simple_messages(
                    session_id
                )
            )

            try:

                answer, sources = (
                    rag_engine.answer_with_context(
                        query,
                        chat_history=history,
                    )
                )

                if sources:

                    answer += (
                        "\n\n*Sources: "
                        + ", ".join(sources)
                        + "*"
                    )

                chat_db.add_message(
                    session_id,
                    "assistant",
                    answer,
                )

            except Exception as e:

                st.error(
                    f"Technical error: {e}"
                )

            st.rerun()

    # --------------------------------------------------------
    # QUICK ACTION ROW 2
    # --------------------------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:

        if st.button(
            "🔐  Reset my password",
            use_container_width=True,
        ):

            session_id = (
                chat_db.create_session(
                    "Password reset"
                )
            )

            st.session_state.current_session_id = (
                session_id
            )

            query = (
                "How do I reset my password?"
            )

            chat_db.add_message(
                session_id,
                "user",
                query,
            )

            history = (
                chat_db.get_simple_messages(
                    session_id
                )
            )

            try:

                answer, sources = (
                    rag_engine.answer_with_context(
                        query,
                        chat_history=history,
                    )
                )

                if sources:

                    answer += (
                        "\n\n*Sources: "
                        + ", ".join(sources)
                        + "*"
                    )

                chat_db.add_message(
                    session_id,
                    "assistant",
                    answer,
                )

            except Exception as e:

                st.error(
                    f"Technical error: {e}"
                )

            st.rerun()

    with col2:

        if st.button(
            "🚚  Shipping help",
            use_container_width=True,
        ):

            session_id = (
                chat_db.create_session(
                    "Shipping help"
                )
            )

            st.session_state.current_session_id = (
                session_id
            )

            query = (
                "I need help with shipping."
            )

            chat_db.add_message(
                session_id,
                "user",
                query,
            )

            history = (
                chat_db.get_simple_messages(
                    session_id
                )
            )

            try:

                answer, sources = (
                    rag_engine.answer_with_context(
                        query,
                        chat_history=history,
                    )
                )

                if sources:

                    answer += (
                        "\n\n*Sources: "
                        + ", ".join(sources)
                        + "*"
                    )

                chat_db.add_message(
                    session_id,
                    "assistant",
                    answer,
                )

            except Exception as e:

                st.error(
                    f"Technical error: {e}"
                )

            st.rerun()

    with col3:

        if st.button(
            "🛍️  Product help",
            use_container_width=True,
        ):

            session_id = (
                chat_db.create_session(
                    "Product help"
                )
            )

            st.session_state.current_session_id = (
                session_id
            )

            query = (
                "I need help with a product."
            )

            chat_db.add_message(
                session_id,
                "user",
                query,
            )

            history = (
                chat_db.get_simple_messages(
                    session_id
                )
            )

            try:

                answer, sources = (
                    rag_engine.answer_with_context(
                        query,
                        chat_history=history,
                    )
                )

                if sources:

                    answer += (
                        "\n\n*Sources: "
                        + ", ".join(sources)
                        + "*"
                    )

                chat_db.add_message(
                    session_id,
                    "assistant",
                    answer,
                )

            except Exception as e:

                st.error(
                    f"Technical error: {e}"
                )

            st.rerun()

    st.markdown(
        '<div class="demo-notice">'
        'Nimbus Gadgets is a fictional company used '
        'for demonstration and testing purposes.'
        '</div>',
        unsafe_allow_html=True,
    )


# ============================================================
# DISPLAY CHAT HISTORY
# ============================================================

if st.session_state.current_session_id:

    messages = (
        chat_db.get_messages(
            st.session_state.current_session_id
        )
    )

    for message_id, role, content in messages:

        with st.chat_message(role):

            # ------------------------------------------------
            # EDIT USER MESSAGE
            # ------------------------------------------------

            if (
                role == "user"
                and
                st.session_state.editing_message_id
                == message_id
            ):

                edited = st.text_area(
                    "Edit your message",
                    value=content,
                    key=f"edit_{message_id}",
                )

                c1, c2 = st.columns(2)

                with c1:

                    if st.button(
                        "Save & regenerate",
                        key=f"save_{message_id}",
                    ):

                        ok, reason = (
                            security.validate_query(
                                edited
                            )
                        )

                        if not ok:

                            st.error(
                                reason
                            )

                        else:

                            chat_db.delete_messages_after(
                                message_id,
                                st.session_state.current_session_id,
                            )

                            chat_db.add_message(
                                st.session_state.current_session_id,
                                "user",
                                edited,
                            )

                            history = (
                                chat_db.get_simple_messages(
                                    st.session_state.current_session_id
                                )
                            )

                            answer, sources = (
                                rag_engine.answer_with_context(
                                    edited,
                                    chat_history=history,
                                )
                            )

                            if sources:

                                answer += (
                                    "\n\n*Sources: "
                                    + ", ".join(sources)
                                    + "*"
                                )

                            chat_db.add_message(
                                st.session_state.current_session_id,
                                "assistant",
                                answer,
                            )

                            st.session_state.editing_message_id = None

                            st.rerun()

                with c2:

                    if st.button(
                        "Cancel",
                        key=f"cancel_{message_id}",
                    ):

                        st.session_state.editing_message_id = None

                        st.rerun()

            else:

                st.markdown(
                    content
                )

                # --------------------------------------------
                # USER MESSAGE BUTTON
                # --------------------------------------------

                if role == "user":

                    if st.button(
                        "✏️ Edit",
                        key=f"edit_button_{message_id}",
                    ):

                        st.session_state.editing_message_id = message_id

                        st.rerun()


# ============================================================
# CHAT INPUT
# ============================================================

query = st.chat_input(
    "Message Nimbus Gadgets Support..."
)


# ============================================================
# SEND MESSAGE
# ============================================================

if query:

    valid, reason = (
        security.validate_query(
            query
        )
    )

    if not valid:

        st.error(
            reason
        )

        st.stop()

    # --------------------------------------------------------
    # CREATE CHAT
    # --------------------------------------------------------

    if (
        st.session_state.current_session_id
        is None
    ):

        title = (
            query[:40]
            + (
                "..."
                if len(query) > 40
                else ""
            )
        )

        st.session_state.current_session_id = (
            chat_db.create_session(
                title
            )
        )

    session_id = (
        st.session_state.current_session_id
    )

    # --------------------------------------------------------
    # SAVE USER MESSAGE
    # --------------------------------------------------------

    chat_db.add_message(
        session_id,
        "user",
        query,
    )

    with st.chat_message("user"):

        st.markdown(
            query
        )

    # --------------------------------------------------------
    # HISTORY
    # --------------------------------------------------------

    history = (
        chat_db.get_simple_messages(
            session_id
        )
    )

    # --------------------------------------------------------
    # AI RESPONSE
    # --------------------------------------------------------

    with st.chat_message(
        "assistant"
    ):

        with st.spinner(
            "Thinking..."
        ):

            try:

                answer, sources = (
                    rag_engine.answer_with_context(
                        query,
                        chat_history=history,
                    )
                )

                if sources:

                    answer += (
                        "\n\n*Sources: "
                        + ", ".join(
                            sources
                        )
                        + "*"
                    )

            except Exception as e:

                answer = (
                    "Sorry, something went wrong. "
                    "Please try again."
                )

                st.error(
                    f"Technical error: {e}"
                )

        st.markdown(
            answer
        )

    # --------------------------------------------------------
    # SAVE AI RESPONSE
    # --------------------------------------------------------

    chat_db.add_message(
        session_id,
        "assistant",
        answer,
    )

    st.rerun()