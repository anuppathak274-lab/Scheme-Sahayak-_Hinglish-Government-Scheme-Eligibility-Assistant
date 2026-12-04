"""Streamlit demo.  Run:  streamlit run app.py"""
import streamlit as st

from src.eligibility import FIELD_LABELS
from src.pipeline import SchemeAssistant
from src.query_parser import STATES, parse_query

st.set_page_config(page_title="Scheme Sahayak", page_icon="🇮🇳", layout="wide")


@st.cache_resource
def get_assistant() -> SchemeAssistant:
    return SchemeAssistant()


asst = get_assistant()

st.title("Scheme Sahayak")
st.caption("Describe your situation in English, Hindi (Roman) or Hinglish and see which government schemes you may qualify for.")

EXAMPLES = [
    "meri age 24 hai, family income 2 lakh, UP se hoon, kya scholarship milegi?",
    "I am a 45 year old farmer from Bihar, income 1.5 lakh, need crop insurance",
    "main ek ladki hoon, 19 saal, obc, student, income 2 lakh, maharashtra",
    "mera chota sa business hai, 30 saal, loan chahiye",
]
choice = st.selectbox("Try an example", [""] + EXAMPLES)
query = st.text_area("Your question", value=choice, height=90,
                     placeholder="e.g. meri age 24 hai, income 2 lakh, UP se hoon, kya scholarship milegi?")
k = st.slider("Number of schemes to show", 3, 10, 5)

if query.strip():
    parsed = parse_query(query)

    with st.sidebar:
        st.header("What I understood")
        st.caption("Wrong or missing? Correct it here and results update.")
        age = st.number_input("Age", 0, 110, value=parsed["age"] or 0, help="0 = unknown")
        income = st.number_input("Annual family income (Rs)", 0, 50_000_000,
                                 value=parsed["income"] or 0, step=10_000, help="0 = unknown")
        state_opts = ["(unknown)"] + sorted(STATES)
        state = st.selectbox("State", state_opts,
                             index=state_opts.index(parsed["state"]) if parsed["state"] in state_opts else 0)
        g_opts = ["(unknown)", "female", "male"]
        gender = st.selectbox("Gender", g_opts, index=g_opts.index(parsed["gender"]) if parsed["gender"] else 0)
        c_opts = ["(unknown)", "SC", "ST", "OBC", "EWS", "General"]
        cat = st.selectbox("Category", c_opts,
                           index=c_opts.index(parsed["social_category"]) if parsed["social_category"] else 0)
        o_opts = ["(unknown)", "farmer", "student", "unemployed", "entrepreneur", "artisan", "vendor", "worker"]
        occ = st.selectbox("Occupation", o_opts,
                           index=o_opts.index(parsed["occupation"]) if parsed["occupation"] else 0)

    profile = {
        "age": age or None,
        "income": income or None,
        "state": None if state == "(unknown)" else state,
        "gender": None if gender == "(unknown)" else gender,
        "social_category": None if cat == "(unknown)" else cat,
        "occupation": None if occ == "(unknown)" else occ,
    }

    matches = asst.recommend(query, k=k, profile=profile)
    if not matches:
        st.warning("No scheme in the database matches this profile.")
    for m in matches:
        s = m.scheme
        badge = "✅ Eligible" if m.status == "eligible" else "❓ Possibly eligible"
        with st.expander(f"{s['name']}  —  {badge}", expanded=m.status == "eligible"):
            st.write(s["description"])
            st.markdown("**Documents needed:** " + ", ".join(s["documents"]))
            st.markdown(f"**Level:** {s['level'].title()}  |  **State:** {s['state']}  |  **Category:** {s['category'].title()}")
            if m.reasons:
                st.markdown("**Why it matched:** " + "; ".join(m.reasons))
            if m.missing:
                st.info("To confirm, add your: " + ", ".join(FIELD_LABELS[x] for x in m.missing))
    st.caption("Sample data for demonstration. Confirm final eligibility on the official scheme portal before applying.")
