
import sqlite3
from google.api_core.exceptions import GoogleAPICallError, RetryError
from google.auth.exceptions import GoogleAuthError
import time
import xml.etree.ElementTree as ET

import pandas as pd
import requests
import streamlit as st

from src.pubmed import discover_papers
from src.ai_engine import analyze_paper, OLLAMA_MODEL

from src.storage import (
    DATABASE_NAME,
    initialize_database,
    save_session,
    list_sessions,
    load_session,
)

from src.evaluation import evaluate_screening


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="ScholarCloud",
    page_icon="ðŸ“š",
    layout="wide",
)

st.markdown('\n<!-- SCHOLARCLOUD_GLASS_THEME -->\n<style>\n.stApp {\n    background:\n        radial-gradient(ellipse at top left,\n            #183F50 0%, transparent 40%),\n        radial-gradient(ellipse at top right,\n            #1C3358 0%, transparent 35%),\n        linear-gradient(145deg, #07111F, #101E30);\n    color: #E2E8F0;\n}\n\n[data-testid="stHeader"] {\n    background: transparent;\n}\n\n[data-testid="stSidebar"] {\n    background: rgba(12,25,42,.85);\n    backdrop-filter: blur(20px);\n    border-right: 1px solid rgba(148,163,184,.16);\n}\n\n.block-container {\n    max-width: 1400px;\n    padding-top: 3rem;\n}\n\nh1, h2, h3 {\n    color: #F1F5F9 !important;\n    letter-spacing: -.5px;\n}\n\n[data-testid="stMetric"],\n[data-testid="stExpander"],\n[data-testid="stForm"] {\n    background: rgba(37,58,80,.35);\n    border: 1px solid rgba(148,163,184,.19);\n    border-radius: 18px;\n    backdrop-filter: blur(16px);\n}\n\n[data-testid="stMetric"] {\n    padding: 20px;\n}\n\n[data-testid="stMetricValue"] {\n    color: #5EEAD4;\n}\n\n.stButton > button,\n.stDownloadButton > button {\n    background: linear-gradient(135deg, #147D83, #126886);\n    color: white;\n    border: 1px solid rgba(94,234,212,.3);\n    border-radius: 12px;\n    font-weight: 600;\n    padding: .65rem 1.4rem;\n}\n\n.stButton > button:hover,\n.stDownloadButton > button:hover {\n    color: white;\n    border-color: #5EEAD4;\n    box-shadow: 0 0 20px rgba(45,212,191,.2);\n}\n\n.stTextInput input,\n.stTextArea textarea {\n    background: rgba(7,20,34,.8) !important;\n    color: #E2E8F0 !important;\n    border-radius: 12px !important;\n}\n\n.scholar-hero {\n    padding: 35px;\n    border-radius: 24px;\n    border: 1px solid rgba(94,234,212,.22);\n    background:\n        linear-gradient(135deg,\n            rgba(20,100,110,.28),\n            rgba(30,50,80,.45));\n    box-shadow: 0 12px 40px rgba(0,0,0,.2);\n    backdrop-filter: blur(20px);\n}\n\n.scholar-brand {\n    color: #5EEAD4;\n    font-size: 12px;\n    letter-spacing: 3px;\n    font-weight: 600;\n}\n\n.scholar-title {\n    font-size: clamp(32px, 5vw, 48px);\n    font-weight: 800;\n    color: #F1F5F9;\n    margin: 12px 0;\n}\n\n.scholar-description {\n    color: #B0C2D5;\n    font-size: 16px;\n}\n\nhr {\n    border-color: rgba(148,163,184,.15);\n}\n</style>\n', unsafe_allow_html=True)


DEFAULT_CRITERIA = (
    "Include original English-language comparative studies "
    "published after 2015 involving health profession learners, "
    "an LLM-based AI intervention, a non-LLM-agent comparison "
    "group, and measured learning effectiveness outcomes. "
    "Exclude systematic reviews, meta-analyses, scoping "
    "reviews, editorials, opinion articles, and study protocols. "
    "Select Review when eligibility cannot be determined."
)


def display_percentage(value):
    """Format evaluation metrics."""

    return f"{value:.1%}" if value is not None else "N/A"


# =========================================================
# DATABASE INITIALIZATION
# =========================================================

try:
    initialize_database()

except (sqlite3.Error, GoogleAPICallError, RetryError, GoogleAuthError) as error:
    st.error(f"Database initialization failed: {error}")
    st.stop()


# =========================================================
# APPLICATION HEADER
# =========================================================

st.markdown('\n<div class="scholar-hero">\n    <div class="scholar-brand">\n        INTELLIGENT RESEARCH WORKSPACE\n    </div>\n    <h1 class="scholar-title">ScholarCloud</h1>\n    <div class="scholar-description">\n        Discover. Screen. Verify. Review.\n    </div>\n</div>\n', unsafe_allow_html=True)

st.caption(
    "AI-powered research discovery and literature screening platform"
)

st.divider()


# =========================================================
# SIDEBAR AND RESEARCH HISTORY
# =========================================================

with st.sidebar:

    st.header("Search Settings")

    max_results = st.slider(
        "Number of papers",
        min_value=5,
        max_value=30,
        value=10,
    )

    st.info(
        "Research publications are retrieved from PubMed."
    )

    st.divider()

    st.header("AI Configuration")

    st.write("**Inference engine:** Ollama")
    st.write("**Model:**", OLLAMA_MODEL)
    st.write("**Database:**", DATABASE_NAME)

    st.divider()

    st.header("Research History")

    try:

        saved_sessions = list_sessions()

        if saved_sessions:

            session_options = {
                item["session_id"]: (
                    f"{item['query']} | "
                    f"{item['created_at']} | "
                    f"{item['session_id'][:8]}"
                )
                for item in saved_sessions
            }

            selected_session = st.selectbox(
                "Select a saved session",
                options=list(session_options),
                format_func=lambda sid: session_options[sid],
            )

            if st.button("Load Research Session"):

                saved = load_session(selected_session)

                if saved:

                    st.session_state["papers"] = saved["papers"]

                    st.session_state["analysis_results"] = (
                        saved["results"]
                    )

                    st.session_state["analyzed_criteria"] = (
                        saved["criteria"]
                    )

                    st.session_state["active_query"] = (
                        saved["query"]
                    )

                    st.session_state["research_query_input"] = (
                        saved["query"]
                    )

                    st.session_state["criteria_input"] = (
                        saved["criteria"]
                    )

                    st.session_state["loaded_session_id"] = (
                        saved["session_id"]
                    )

                    st.session_state.pop(
                        "analysis_failures", None
                    )

                    st.session_state["review_run"] = (
                        st.session_state.get("review_run", 0) + 1
                    )

                    st.success("Research session loaded.")

        else:

            st.info("No saved research sessions.")

    except (sqlite3.Error, GoogleAPICallError, RetryError, GoogleAuthError) as error:

        st.error(f"Unable to load history: {error}")

    st.divider()

    st.caption(
        "ScholarCloud is a research assistance tool. "
        "AI recommendations require human verification."
    )


# =========================================================
# RESEARCH DISCOVERY
# =========================================================

st.header("Research Discovery")

query = st.text_input(
    "Enter your research topic",
    placeholder="Artificial intelligence in medical education",
    key="research_query_input",
)

if st.button("Search papers", type="primary"):

    if not query.strip():

        st.warning("Please enter a research topic.")

    else:

        try:

            with st.spinner("Searching PubMed..."):

                retrieved_papers = discover_papers(
                    query.strip(),
                    max_results,
                )

            st.session_state["papers"] = retrieved_papers

            st.session_state["active_query"] = query.strip()

            st.session_state.pop(
                "analysis_results", None
            )

            st.session_state.pop(
                "analyzed_criteria", None
            )

            st.session_state.pop(
                "loaded_session_id", None
            )

            st.session_state.pop(
                "analysis_failures", None
            )

            st.success(
                f"Retrieved {len(retrieved_papers)} publications."
            )

        except (
            requests.RequestException,
            ValueError,
            KeyError,
            ET.ParseError,
        ) as error:

            st.error(f"Search failed: {error}")

            st.info(
                "Any previous successful research results "
                "have been preserved."
            )


# =========================================================
# DISPLAY RESEARCH RESULTS
# =========================================================

if "papers" in st.session_state:

    papers = st.session_state["papers"]

    st.caption(
        f"Active research query: "
        f"{st.session_state.get('active_query', '')}"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Papers Retrieved",
        len(papers),
    )

    col2.metric(
        "Abstracts Available",
        sum(
            bool(paper.get("abstract"))
            for paper in papers
        ),
    )

    col3.metric(
        "DOIs Available",
        sum(
            bool(paper.get("doi"))
            for paper in papers
        ),
    )

    st.divider()

    st.subheader("Research Results")

    if not papers:

        st.info("No matching publications found.")

    for index, paper in enumerate(papers, start=1):

        with st.expander(
            f"{index}. {paper['title']}"
        ):

            st.write(
                "**Publication Year:**",
                paper.get("year", "Unknown"),
            )

            st.write(
                "**PubMed ID:**",
                paper["pmid"],
            )

            st.write(
                "**DOI:**",
                paper.get("doi") or "Unavailable",
            )

            st.write(
                "**Journal:**",
                paper.get("journal", "Unknown"),
            )

            st.write(
                "**Authors:**",
                ", ".join(
                    paper.get("authors", [])
                ) or "Not reported",
            )

            st.write(
                "**Languages:**",
                ", ".join(
                    paper.get("languages", [])
                ) or "Not reported",
            )

            st.write(
                "**Publication types:**",
                ", ".join(
                    paper.get("publication_types", [])
                ) or "Not reported",
            )

            st.markdown("### Abstract")

            st.write(
                paper.get("abstract")
                or "Abstract unavailable."
            )

            st.link_button(
                "View Original Publication",
                paper["url"],
                key=f"publication_{paper['pmid']}",
            )

    if papers:

        dataframe = pd.DataFrame(papers)

        st.download_button(
            label="Download Research Results (CSV)",
            data=dataframe.to_csv(index=False),
            file_name="research_results.csv",
            mime="text/csv",
        )


# =========================================================
# AI RESEARCH SCREENING
# =========================================================

if st.session_state.get("papers"):

    st.divider()

    st.header("AI Research Screening")

    st.caption(
        f"Preliminary abstract-based screening powered by "
        f"{OLLAMA_MODEL} and Ollama. "
        "Human verification is required."
    )

    if "criteria_input" not in st.session_state:

        st.session_state["criteria_input"] = (
            DEFAULT_CRITERIA
        )

    criteria = st.text_area(
        "Enter your eligibility criteria",
        key="criteria_input",
        height=180,
    )

    papers = st.session_state["papers"]

    analysis_limit = st.number_input(
        "Number of papers to analyze",
        min_value=1,
        max_value=len(papers),
        value=min(5, len(papers)),
        step=1,
    )

    if st.button(
        "Analyze Research Papers",
        type="primary",
    ):

        if not criteria.strip():

            st.warning(
                "Please enter eligibility criteria."
            )

        else:

            st.session_state["review_run"] = (
                st.session_state.get("review_run", 0) + 1
            )

            st.session_state.pop(
                "loaded_session_id", None
            )

            results = []
            failures = []

            selected_papers = papers[
                :int(analysis_limit)
            ]

            st.session_state["analysis_results"] = (
                results
            )

            st.session_state["analyzed_criteria"] = (
                criteria.strip()
            )

            st.session_state["analysis_failures"] = (
                failures
            )

            progress = st.progress(0)

            status = st.empty()

            for index, paper in enumerate(
                selected_papers
            ):

                status.write(
                    f"Analyzing paper {index + 1} "
                    f"of {len(selected_papers)}..."
                )

                start_time = time.perf_counter()

                try:

                    analysis = analyze_paper(
                        paper,
                        criteria.strip(),
                    )

                    results.append({

                        "pmid": paper["pmid"],

                        "title": paper["title"],

                        "year": paper.get(
                            "year", "Unknown"
                        ),

                        "url": paper["url"],

                        **analysis,

                        "human_decision": "Pending",

                        "reviewer_notes": "",

                        "processing_seconds": round(
                            time.perf_counter() - start_time,
                            2,
                        ),

                    })

                except Exception as error:

                    failures.append({
                        "pmid": paper["pmid"],
                        "title": paper["title"],
                        "error": str(error),
                    })

                    st.warning(
                        f"Analysis failed for PMID "
                        f"{paper['pmid']}: {error}"
                    )

                progress.progress(
                    (index + 1) / len(selected_papers)
                )

            st.session_state["analysis_results"] = (
                results
            )

            st.session_state["analysis_failures"] = (
                failures
            )

            status.write(
                f"Analyzed {len(results)} of "
                f"{len(selected_papers)} papers."
            )

            if results:

                st.success(
                    "AI screening completed."
                )

            if failures:

                st.warning(
                    f"{len(failures)} publications "
                    "could not be analyzed."
                )


# =========================================================
# SCREENING FAILURE REPORT
# =========================================================

if st.session_state.get("analysis_failures"):

    st.subheader("Analysis Failures")

    st.dataframe(
        pd.DataFrame(
            st.session_state["analysis_failures"]
        ),
        hide_index=True,
    )

    st.caption(
        "Failed analyses are excluded from evaluation metrics. "
        "You may rerun screening after resolving the error."
    )


# =========================================================
# DISPLAY AI SCREENING RESULTS
# =========================================================

if st.session_state.get("analysis_results"):

    results = st.session_state["analysis_results"]

    df = pd.DataFrame(results)

    st.divider()

    st.header("Research Screening Report")

    st.caption(
        "Criteria used: "
        + st.session_state.get(
            "analyzed_criteria", ""
        )
    )

    models_used = sorted({
        result.get("model") or "Unknown"
        for result in results
    })

    st.caption(
        f"Screening model: {', '.join(models_used)}. "
        "Human verification is required."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Analyzed",
        len(df),
    )

    col2.metric(
        "Include",
        int(
            (df["decision"] == "Include").sum()
        ),
    )

    col3.metric(
        "Exclude",
        int(
            (df["decision"] == "Exclude").sum()
        ),
    )

    col4.metric(
        "Review",
        int(
            (df["decision"] == "Review").sum()
        ),
    )


    # SCHOLARCLOUD_RESEARCH_UI_V2

    st.subheader("Research Findings at a Glance")

    ai_counts = df["decision"].value_counts()

    included_count = int(ai_counts.get("Include", 0))
    excluded_count = int(ai_counts.get("Exclude", 0))
    review_count = int(ai_counts.get("Review", 0))

    st.markdown(
        f"**{len(df)} publications screened.** "
        f"{included_count} potentially eligible, "
        f"{excluded_count} recommended for exclusion, "
        f"and {review_count} requiring further review."
    )

    if included_count:
        st.success(
            f"Prioritize {included_count} potentially eligible "
            "publications for full-text assessment."
        )

    if review_count:
        st.warning(
            f"{review_count} publications require additional "
            "information or independent human review."
        )

    if included_count == 0:
        st.info(
            "No publications were recommended for inclusion. "
            "Consider reviewing the criteria or refining the search."
        )

    st.caption(
        "AI recommendations are preliminary. "
        "Final eligibility must be confirmed by a researcher."
    )

    with st.expander("AI Screening Distribution", expanded=False):
        st.bar_chart(
            df["decision"]
            .value_counts()
            .reindex(
                ["Include", "Exclude", "Review"],
                fill_value=0,
            )
        )


    # =====================================================
    # COMPARATIVE RESEARCH TABLE
    # =====================================================

    st.subheader("Research Shortlist")

    decision_filter = st.multiselect(
        "Filter AI recommendations",
        options=[
            "Include",
            "Exclude",
            "Review",
        ],
        default=[
            "Include",
            "Exclude",
            "Review",
        ],
    )

    filtered_df = df[
        df["decision"].isin(decision_filter)
    ]


    filtered_df = filtered_df.sort_values(
        "decision",
        key=lambda values: values.map({
            "Include": 0,
            "Review": 1,
            "Exclude": 2,
        }).fillna(3),
        kind="stable",
    )

    st.dataframe(
        filtered_df[[
            "title",
            "year",
            "decision",
            "population",
            "methodology",
            "intervention",
            "comparator",
            "outcomes",
            "processing_seconds",
        ]],
        hide_index=True,
        use_container_width=True,
    )


    # =====================================================
    # HUMAN-IN-THE-LOOP VERIFICATION
    # =====================================================

    st.subheader(
        "Publication Profiles and Human Review"
    )

    review_options = [
        "Pending",
        "Include",
        "Exclude",
        "Review",
    ]

    review_run = st.session_state.get(
        "review_run", 0
    )

    for result in results:

        pmid = result["pmid"]

        result.setdefault(
            "human_decision", "Pending"
        )

        result.setdefault(
            "reviewer_notes", ""
        )

        with st.expander(
            f"{result['decision']} - "
            f"{result['title']}"
        ):

            st.write(
                "**Original AI decision:**",
                result.get("original_ai_decision")
                or "Not available",
            )

            st.write(
                "**Validated AI recommendation:**",
                result["decision"],
            )

            st.write(
                "**AI model:**",
                result.get("model", "Unknown"),
            )

            if result.get(
                "evidence_verified", False
            ):

                st.success(
                    "Supporting quotation matched "
                    "the abstract."
                )

            else:

                st.warning(
                    "Supporting evidence requires "
                    "verification."
                )

            st.caption(
                "Quotation matching does not establish "
                "scientific correctness."
            )

            st.write(
                "**Summary:**",
                result["summary"],
            )

            st.write(
                "**Screening reason:**",
                result["reason"],
            )

            st.write(
                "**Population:**",
                result["population"],
            )

            st.write(
                "**Methodology:**",
                result["methodology"],
            )

            st.write(
                "**Intervention:**",
                result["intervention"],
            )

            st.write(
                "**Comparator:**",
                result["comparator"],
            )

            st.write(
                "**Outcomes:**",
                result["outcomes"],
            )

            st.write(
                "**Supporting evidence:**",
                result["evidence"]
                or "Requires verification.",
            )

            st.write(
                "**Processing time:**",
                result["processing_seconds"],
                "seconds",
            )

            st.link_button(
                "View Original Publication",
                result["url"],
                key=f"source_{pmid}",
            )

            st.divider()

            st.markdown("#### Human Verification")

            result["human_decision"] = st.selectbox(
                "Human screening decision",
                options=review_options,
                index=review_options.index(
                    result["human_decision"]
                ),
                key=f"human_{pmid}_{review_run}",
            )

            result["reviewer_notes"] = st.text_area(
                "Reviewer notes",
                value=result["reviewer_notes"],
                key=f"notes_{pmid}_{review_run}",
                placeholder=(
                    "Explain your screening decision."
                ),
            )

    st.session_state["analysis_results"] = (
        results
    )

    # Rebuild the table after researcher decisions.
    df = pd.DataFrame(results)


    # =====================================================
    # HUMAN SCREENING DASHBOARD
    # =====================================================

    st.divider()

    st.subheader("Human Review Summary")

    col1, col2, col3, col4 = st.columns(4)

    for column, decision in zip(
        [col1, col2, col3, col4],
        review_options,
    ):

        column.metric(
            decision,
            int(
                (df["human_decision"] == decision).sum()
            ),
        )

    with st.expander("Human Screening Distribution", expanded=False):
        st.bar_chart(
            df["human_decision"]
            .value_counts()
            .reindex(
                review_options,
                fill_value=0,
            )
        )


    # =====================================================
    # FINAL RESEARCH TABLE
    # =====================================================

    st.subheader("Final Screening Decisions")

    st.dataframe(
        df[[
            "pmid",
            "title",
            "decision",
            "human_decision",
            "evidence_verified",
            "reviewer_notes",
        ]],
        hide_index=True,
        use_container_width=True,
    )

    export_df = df.copy()

    export_df["research_query"] = (
        st.session_state.get(
            "active_query", ""
        )
    )

    export_df["eligibility_criteria"] = (
        st.session_state.get(
            "analyzed_criteria", ""
        )
    )

    st.download_button(
        label="Download Complete Research Analysis (CSV)",
        data=export_df.to_csv(index=False),
        file_name="scholarcloud_analysis.csv",
        mime="text/csv",
    )


    # =====================================================
    # SAVE RESEARCH SESSION
    # =====================================================

    st.divider()

    st.subheader("Save Research Session")

    st.caption(
        "Save publications, screening criteria, "
        "AI recommendations and human decisions."
    )

    if st.button(
        "Save Research Session",
        type="primary",
    ):

        try:

            session_id = save_session(

                query=st.session_state.get(
                    "active_query", ""
                ),

                criteria=st.session_state.get(
                    "analyzed_criteria", ""
                ),

                papers=st.session_state.get(
                    "papers", []
                ),

                results=results,

            )

            st.success(
                f"Research session saved successfully. "
                f"Session ID: {session_id[:8]}"
            )

            st.info(
                "The session will appear in Research History "
                "after the next page interaction."
            )

        except (
            sqlite3.Error,
            GoogleAPICallError,
            RetryError,
            GoogleAuthError,
            ValueError,
        ) as error:

            st.error(
                f"Unable to save session: {error}"
            )


    # =====================================================
    # AI PERFORMANCE EVALUATION
    # =====================================================

    st.divider()

    with st.expander("Advanced AI Evaluation", expanded=False):

        st.caption(
            "Agreement between AI recommendations and "
            "human screening decisions. Independently "
            "verified labels are required for a valid "
            "accuracy evaluation."
        )

        evaluation = evaluate_screening(results)

        if evaluation["comparable_papers"] == 0:

            st.info(
                "Complete human screening to calculate "
                "AI performance metrics."
            )

        else:

            st.caption(
                f"Evaluation based on "
                f"{evaluation['comparable_papers']} "
                "comparable human-labelled papers. "
                "AI Review decisions are reported separately."
            )

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Accuracy",
                display_percentage(
                    evaluation["accuracy"]
                ),
            )

            col2.metric(
                "Precision",
                display_percentage(
                    evaluation["precision"]
                ),
            )

            col3.metric(
                "Recall",
                display_percentage(
                    evaluation["recall"]
                ),
            )

            col4.metric(
                "F1 Score",
                display_percentage(
                    evaluation["f1_score"]
                ),
            )

            # Confusion matrix
            confusion_matrix = pd.DataFrame(
                [
                    [
                        evaluation["true_positive"],
                        evaluation["false_negative"],
                    ],
                    [
                        evaluation["false_positive"],
                        evaluation["true_negative"],
                    ],
                ],
                index=[
                    "Actual Include",
                    "Actual Exclude",
                ],
                columns=[
                    "AI Include",
                    "AI Exclude",
                ],
            )

            st.subheader("Confusion Matrix")

            st.dataframe(
                confusion_matrix,
                use_container_width=True,
            )


        # =====================================================
        # ADDITIONAL PERFORMANCE METRICS
        # =====================================================

        st.subheader("Additional Performance Metrics")

        col5, col6, col7, col8 = st.columns(4)

        col5.metric(
            "Evidence Verification",
            display_percentage(
                evaluation["evidence_verification_rate"]
            ),
        )

        col6.metric(
            "Decision Coverage",
            display_percentage(
                evaluation["decision_coverage"]
            ),
        )

        col7.metric(
            "Human Override Rate",
            display_percentage(
                evaluation["human_override_rate"]
            ),
        )

        average_time = evaluation[
            "average_processing_seconds"
        ]

        col8.metric(
            "Average Processing Time",
            (
                f"{average_time:.2f} s"
                if average_time is not None
                else "N/A"
            ),
        )

        st.write(
            "**Human-labelled papers:**",
            evaluation["human_labeled"],
        )

        st.write(
            "**Comparable papers:**",
            evaluation["comparable_papers"],
        )

        st.write(
            "**AI Review decisions:**",
            evaluation["ai_review_count"],
        )

        st.write(
            "**AI abstentions on human-labelled papers:**",
            evaluation["ai_abstentions_on_labeled"],
        )


        # =====================================================
        # PERFORMANCE VISUALIZATION
        # =====================================================

        st.subheader("Processing Time by Publication")

        processing_df = df[[
            "pmid",
            "processing_seconds",
        ]].copy()

        processing_df = processing_df.set_index(
            "pmid"
        )

        st.bar_chart(
            processing_df["processing_seconds"]
        )


    # =====================================================
    # EVALUATION REPORT EXPORT
    # =====================================================

    evaluation_df = pd.DataFrame([
        evaluation
    ])

    evaluation_df["research_query"] = (
        st.session_state.get(
            "active_query", ""
        )
    )

    evaluation_df["eligibility_criteria"] = (
        st.session_state.get(
            "analyzed_criteria", ""
        )
    )

    evaluation_df["models"] = ", ".join(
        models_used
    )

    st.download_button(
        label="Download Evaluation Report (CSV)",
        data=evaluation_df.to_csv(index=False),
        file_name="scholarcloud_evaluation.csv",
        mime="text/csv",
    )


# =========================================================
# APPLICATION FOOTER
# =========================================================




