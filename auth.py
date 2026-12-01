import streamlit as st


def is_logged_in():
    return bool(st.user.is_logged_in)


def get_current_user():

    if not is_logged_in():
        return None

    return {
        "email": st.user.email,
        "name": st.user.name,
        "picture": getattr(st.user, "picture", ""),
    }


def login_screen():

    if is_logged_in():
        return True

    st.markdown(
        """
        <div style="
            max-width:500px;
            margin:140px auto;
            text-align:center;
        ">

            <div style="font-size:60px;">
                💬
            </div>

            <h1>AI Support</h1>

            <p style="color:#777;font-size:16px;">
                Sign in with Google to continue.
            </p>

        </div>
        """,
        unsafe_allow_html=True,
    )

    st.login()

    st.stop()


def logout():
    st.logout()