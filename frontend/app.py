
import sys
import json

from pathlib import Path

import pandas as pd
import streamlit as st
import torch


ROOT_DIR = Path(__file__).resolve().parents[1]

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


from application.services import ApplicationService

from ai_engine.matching.hybrid_ranker import load_config


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="SmartCV AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# GLOBAL STYLING
# ============================================================

st.markdown("""
<style>

    .block-container {
        max-width: 1500px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    [data-testid="stMetric"] {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 18px;
    }

    [data-testid="stSidebar"] {
        border-right: 1px solid #334155;
    }

    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
    }

    .stDownloadButton > button {
        border-radius: 8px;
    }

    h1, h2, h3 {
        letter-spacing: -0.5px;
    }

</style>
""", unsafe_allow_html=True)


# ============================================================
# APPLICATION SERVICE
# ============================================================

@st.cache_resource(show_spinner=False)
def get_service(device, use_qdrant):

    return ApplicationService(
        device=device,
        use_qdrant=use_qdrant
    )


# ============================================================
# UTILITIES
# ============================================================

def safe_number(value, default=0):

    if value is None:
        return default

    try:
        return float(value)
    except (ValueError, TypeError):
        return default


def skill_labels(skills):

    labels = []

    for skill in skills:

        if isinstance(skill, str):
            label = skill

        elif isinstance(skill, dict):

            label = (
                skill.get("label")
                or skill.get("job_label")
                or skill.get("candidate_label")
                or skill.get("id")
            )

        else:
            continue

        if label and label not in labels:
            labels.append(label)

    return labels


def format_coverage(value):

    if value is None:
        return "Unknown"

    return f"{value * 100:.1f}%"


def format_candidate(candidate):

    return (
        f"{candidate['file_name']} "
        f"— ID {candidate['id']}"
    )


def page_header(title, description):

    st.title(title)

    st.caption(description)

    st.divider()


def read_json(path):

    if not path.is_file():
        return None

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def display_error(error):

    st.error(str(error))


# ============================================================
# PROFILE COMPONENTS
# ============================================================

def display_profile(profile):

    skills = profile.get("skills", [])

    experiences = profile.get(
        "experiences", []
    )

    education = profile.get(
        "education", []
    )

    languages = profile.get(
        "languages", []
    )

    columns = st.columns(4)

    columns[0].metric(
        "Detected skills",
        len(skills)
    )

    columns[1].metric(
        "Experiences",
        len(experiences)
    )

    columns[2].metric(
        "Education",
        len(education)
    )

    columns[3].metric(
        "Languages",
        len(languages)
    )

    tabs = st.tabs([
        "Overview",
        "Skills",
        "Experience",
        "Education",
        "Additional information"
    ])

    with tabs[0]:

        st.subheader(
            "Professional summary"
        )

        summary = profile.get(
            "professional_summary"
        )

        if summary:
            st.write(summary)

        else:
            st.info(
                "No explicit professional summary detected."
            )

        years = profile.get(
            "total_experience_years"
        )

        if years is not None:

            st.metric(
                "Estimated experience",
                f"{years} years"
            )

            st.caption(
                "Automatically estimated from detected "
                "employment dates. Manual review required."
            )

        warnings = profile.get(
            "warnings", []
        )

        for warning in warnings:
            st.warning(str(warning))

    with tabs[1]:

        st.subheader(
            "Detected professional skills"
        )

        labels = skill_labels(skills)

        if labels:

            st.dataframe(
                pd.DataFrame({
                    "Skill": labels
                }),
                hide_index=True,
                use_container_width=True
            )

        else:

            st.info("No skills detected.")

        for key, title in (
            ("learning_skills", "Skills in progress"),
            ("negated_skills", "Negated skills"),
            ("conflicting_skills", "Conflicting skills"),
            ("interest_skills", "Skills of interest")
        ):

            values = skill_labels(
                profile.get(key, [])
            )

            if values:

                st.subheader(title)

                st.write(", ".join(values))

    with tabs[2]:

        if not experiences:

            st.info(
                "No structured experience detected."
            )

        for index, experience in enumerate(
            experiences,
            start=1
        ):

            title = (
                experience.get("job_title")
                or f"Experience {index}"
            )

            with st.expander(
                title,
                expanded=index == 1
            ):

                company = experience.get(
                    "company"
                )

                if company:

                    st.write(
                        "Company:",
                        company
                    )

                dates = (
                    experience.get("date_range")
                    or {}
                )

                if dates:

                    st.caption(
                        f"{dates.get('start_date', '?')} "
                        "— "
                        f"{dates.get('end_date') or 'Unknown'}"
                    )

                description = (
                    experience.get("description")
                    or experience.get("raw_text")
                )

                if description:

                    st.write(description)

    with tabs[3]:

        if not education:

            st.info(
                "No structured education detected."
            )

        for index, item in enumerate(
            education,
            start=1
        ):

            with st.container(border=True):

                st.subheader(
                    item.get("degree")
                    or f"Education {index}"
                )

                for field in (
                    "institution",
                    "field",
                    "graduation_year"
                ):

                    value = item.get(field)

                    if value:

                        st.write(
                            f"{field.replace('_', ' ').title()}:",
                            value
                        )

                if item.get("raw_text"):

                    st.caption(
                        item["raw_text"]
                    )

    with tabs[4]:

        for key, title in (
            ("languages", "Languages"),
            ("certifications", "Certifications"),
            ("projects", "Projects")
        ):

            st.subheader(title)

            items = profile.get(key, [])

            if not items:

                st.caption("Nothing detected.")

            elif isinstance(items[0], dict):

                st.dataframe(
                    pd.DataFrame(items),
                    hide_index=True,
                    use_container_width=True
                )

            else:

                for item in items:
                    st.write(item)


# ============================================================
# JOB COMPONENTS
# ============================================================

def display_job(job):

    profile = job.get("profile", job)

    st.subheader(
        job.get("job_title")
        or "Untitled job"
    )

    st.caption(
        job.get("company")
        or "Unknown company"
    )

    col1, col2 = st.columns(2)

    required = skill_labels(
        profile.get("required_skills", [])
    )

    preferred = skill_labels(
        profile.get("preferred_skills", [])
    )

    col1.metric(
        "Required skills",
        len(required)
    )

    col2.metric(
        "Preferred skills",
        len(preferred)
    )

    if required:

        st.markdown("**Required skills**")

        st.write(", ".join(required))

    if preferred:

        st.markdown("**Preferred skills**")

        st.write(", ".join(preferred))

    years = profile.get(
        "minimum_experience_years"
    )

    if years is not None:

        st.write(
            "Detected minimum experience:",
            f"{years} years"
        )

    responsibilities = profile.get(
        "responsibilities", []
    )

    if responsibilities:

        st.markdown("**Responsibilities**")

        for item in responsibilities:
            st.write(item)

    description = profile.get(
        "cleaned_description"
    )

    if description:

        with st.expander(
            "Complete job description"
        ):

            st.text(description)


# ============================================================
# MATCHING COMPONENTS
# ============================================================

def display_matches(results):

    if not results:

        st.info(
            "No matching jobs were returned."
        )

        return

    st.subheader(
        "Recommended jobs"
    )

    st.caption(
        "Rank fusion scores are ranking signals, "
        "not hiring probabilities."
    )

    for position, result in enumerate(
        results,
        start=1
    ):

        with st.container(border=True):

            st.subheader(
                f"#{position} — "
                f"{result.get('job_title', 'Untitled job')}"
            )

            st.caption(
                result.get("company")
                or "Unknown company"
            )

            columns = st.columns(3)

            columns[0].metric(
                "Hybrid RRF score",
                f"{safe_number(result.get('hybrid_score')):.5f}"
            )

            columns[1].metric(
                "Required skill coverage",
                format_coverage(
                    result.get("required_coverage")
                )
            )

            columns[2].metric(
                "Matching signals",
                len(
                    result.get(
                        "algorithm_ranks", {}
                    )
                )
            )

            matched = skill_labels(
                result.get("matched_skills", [])
            )

            missing = skill_labels(
                result.get(
                    "missing_required_skills", []
                )
            )

            preferred = skill_labels(
                result.get(
                    "missing_preferred_skills", []
                )
            )

            col1, col2 = st.columns(2)

            with col1:

                st.markdown("**Matched skills**")

                if matched:

                    st.success(
                        ", ".join(matched)
                    )

                else:

                    st.caption(
                        "No explicit overlap detected."
                    )

            with col2:

                st.markdown(
                    "**Required skills not detected**"
                )

                if missing:

                    st.warning(
                        ", ".join(missing)
                    )

                else:

                    st.caption(
                        "No missing required skills identified. "
                        "This does not prove full eligibility."
                    )

            if preferred:

                st.caption(
                    "Preferred skills not detected: "
                    + ", ".join(preferred)
                )

            with st.expander(
                "AI explanation and recommendations"
            ):

                recommendation = result.get(
                    "recommendation", {}
                )

                assessment = recommendation.get(
                    "assessment", "unknown"
                )

                st.write(
                    "Assessment:",
                    assessment.replace("_", " ").title()
                )

                for action in recommendation.get(
                    "suggested_actions", []
                ):

                    st.write("•", action)

                experience = recommendation.get(
                    "experience", {}
                )

                if experience:

                    st.markdown(
                        "**Experience assessment**"
                    )

                    st.write(
                        experience.get(
                            "message", ""
                        )
                    )

                    required_years = experience.get(
                        "required_years"
                    )

                    candidate_years = experience.get(
                        "candidate_estimated_years"
                    )

                    if required_years is not None:

                        st.write(
                            "Required years:",
                            required_years
                        )

                    if candidate_years is not None:

                        st.write(
                            "Estimated candidate years:",
                            candidate_years
                        )

                ranks = result.get(
                    "algorithm_ranks", {}
                )

                if ranks:

                    st.markdown(
                        "**Algorithm ranking contributions**"
                    )

                    rank_frame = pd.DataFrame([
                        {
                            "Algorithm": name,
                            "Rank": rank
                        }
                        for name, rank in ranks.items()
                    ])

                    st.dataframe(
                        rank_frame,
                        hide_index=True,
                        use_container_width=True
                    )

                st.caption(
                    recommendation.get(
                        "disclaimer", ""
                    )
                )


# ============================================================
# PAGE 1 — DASHBOARD
# ============================================================

def dashboard_page(service):

    page_header(
        "Dashboard",
        "AI-powered resume intelligence and career matching"
    )

    statistics = service.get_statistics()

    columns = st.columns(4)

    columns[0].metric(
        "Indexed jobs",
        f"{statistics['jobs']:,}"
    )

    columns[1].metric(
        "Analyzed CVs",
        statistics["candidates"]
    )

    columns[2].metric(
        "Matching engines",
        5
    )

    columns[3].metric(
        "Matching sessions",
        statistics["matching_history"]
    )

    st.subheader(
        "Hybrid matching architecture"
    )

    config = load_config()

    weights = config.get_weights()

    chart_data = pd.DataFrame({
        "Algorithm": [
            name.upper()
            for name in weights
        ],

        "Weight (%)": [
            value * 100
            for value in weights.values()
        ]
    })

    left, right = st.columns(
        [2, 1]
    )

    with left:

        st.bar_chart(
            chart_data.set_index("Algorithm")
        )

    with right:

        with st.container(border=True):

            st.markdown(
                "### System configuration"
            )

            st.write(
                "Compute device:",
                statistics["device"].upper()
            )

            st.write(
                "Vector backend:",
                statistics["vector_backend"]
            )

            st.write(
                "Embedding dimensions:",
                384
            )

            st.write(
                "Retrieval depth:",
                config.retrieval_k
            )

            st.write(
                "RRF constant:",
                config.rrf_constant
            )

            st.write(
                "NLP loaded:",
                statistics["nlp_loaded"]
            )

            st.write(
                "Matching loaded:",
                statistics["matching_loaded"]
            )

    st.subheader(
        "Application workflow"
    )

    columns = st.columns(4)

    steps = [
        ("01", "Upload CV", "PDF extraction"),
        ("02", "Analyze", "NLP and ESCO"),
        ("03", "Match", "Hybrid retrieval"),
        ("04", "Explore", "Recommendations")
    ]

    for column, step in zip(
        columns,
        steps
    ):

        with column:

            with st.container(border=True):

                st.caption(step[0])

                st.subheader(step[1])

                st.write(step[2])

    st.info(
        "SmartCV AI is a research and portfolio application. "
        "Its recommendations support exploration and do not "
        "constitute automated hiring decisions."
    )


# ============================================================
# PAGE 2 — CV ANALYZER
# ============================================================

def cv_analyzer_page(service):

    page_header(
        "CV Analyzer",
        "Extract professional information from a PDF resume"
    )

    uploaded = st.file_uploader(
        "Upload your resume",
        type=["pdf"],
        help="Maximum file size: 20 MB"
    )

    language_option = st.selectbox(
        "Resume language",
        [
            "Automatic detection",
            "English",
            "French"
        ]
    )

    language_map = {
        "Automatic detection": None,
        "English": "en",
        "French": "fr"
    }

    consent = st.checkbox(
        "I agree to store the extracted resume text "
        "and profile in the local database."
    )

    analyze = st.button(
        "Analyze resume",
        type="primary",
        disabled=uploaded is None or not consent
    )

    if analyze:

        try:

            with st.spinner(
                "Extracting and analyzing your resume..."
            ):

                analysis = service.analyze_cv(
                    file_name=uploaded.name,

                    file_bytes=uploaded.getvalue(),

                    language=language_map[
                        language_option
                    ]
                )

            st.session_state[
                "active_candidate_id"
            ] = analysis["candidate_id"]

            st.success(
                "Resume analyzed successfully."
            )

            st.caption(
                f"Analysis time: "
                f"{analysis['execution_time_s']:.2f}s"
            )

            if analysis["cached"]:

                st.caption(
                    "Existing analysis retrieved from SQLite."
                )

        except Exception as error:

            display_error(error)

    st.divider()

    st.subheader(
        "Saved candidate profiles"
    )

    candidates = service.candidates.list_all()

    if not candidates:

        st.info(
            "Upload a resume to create your first profile."
        )

        return

    candidate_map = {
        candidate["id"]: candidate
        for candidate in candidates
    }

    candidate_ids = list(candidate_map)

    active_id = st.session_state.get(
        "active_candidate_id"
    )

    default_index = (
        candidate_ids.index(active_id)
        if active_id in candidate_ids
        else 0
    )

    selected_id = st.selectbox(
        "Select candidate",
        candidate_ids,
        index=default_index,
        format_func=lambda value: format_candidate(
            candidate_map[value]
        ),
        key="cv_profile_selector"
    )

    candidate = service.candidates.get(
        selected_id
    )

    if candidate is None:
        return

    st.session_state[
        "active_candidate_id"
    ] = selected_id

    st.caption(
        f"Language: {candidate['language'].upper()}"
    )

    display_profile(
        candidate["profile"]
    )

    st.download_button(
        "Download extracted profile (JSON)",

        data=json.dumps(
            candidate["profile"],
            ensure_ascii=False,
            indent=2
        ),

        file_name="candidate_profile.json",

        mime="application/json"
    )


# ============================================================
# PAGE 3 — JOB EXPLORER
# ============================================================

def job_explorer_page(service):

    page_header(
        "Job Explorer",
        "Browse the indexed job posting corpus"
    )

    st.metric(
        "Available jobs",
        f"{service.jobs.count():,}"
    )

    with st.form("job_search_form"):

        keyword = st.text_input(
            "Job title or company",
            placeholder="Accountant, Python, Google..."
        )

        columns = st.columns(2)

        language = columns[0].selectbox(
            "Language",
            ["All", "English", "French"]
        )

        limit = columns[1].selectbox(
            "Results per page",
            [20, 50, 100]
        )

        submitted = st.form_submit_button(
            "Search jobs",
            type="primary"
        )

    if submitted:

        st.session_state["job_filters"] = {
            "keyword": keyword,

            "language": {
                "All": None,
                "English": "en",
                "French": "fr"
            }[language],

            "limit": limit
        }

        st.session_state["job_page"] = 0

    filters = st.session_state.get(
        "job_filters",
        {
            "keyword": "",
            "language": None,
            "limit": 20
        }
    )

    page = st.session_state.get(
        "job_page", 0
    )

    results = service.jobs.search(
        **filters,
        offset=page * filters["limit"]
    )

    st.caption(
        f"Page {page + 1} — "
        f"{len(results)} jobs displayed"
    )

    if results:

        frame = pd.DataFrame(results)

        st.dataframe(
            frame[[
                "job_title",
                "company",
                "language"
            ]],

            hide_index=True,

            use_container_width=True
        )

        job_map = {
            job["id"]: job
            for job in results
        }

        selected_id = st.selectbox(
            "Inspect a job",
            list(job_map),

            format_func=lambda value: (
                f"{job_map[value]['job_title']} — "
                f"{job_map[value].get('company') or 'Unknown'}"
            )
        )

        job = service.jobs.get(
            selected_id
        )

        if job:

            with st.container(border=True):

                display_job(job)

    else:

        st.info(
            "No jobs found on this page."
        )

    previous, next_page = st.columns(2)

    if previous.button(
        "Previous page",
        disabled=page == 0
    ):

        st.session_state[
            "job_page"
        ] = page - 1

        st.rerun()

    if next_page.button(
        "Next page",
        disabled=(
            len(results) < filters["limit"]
        )
    ):

        st.session_state[
            "job_page"
        ] = page + 1

        st.rerun()


# ============================================================
# PAGE 4 — SMART MATCHING
# ============================================================

def matching_page(service):

    page_header(
        "Smart Matching",
        "Find relevant jobs using the optimized hybrid engine"
    )

    candidates = service.candidates.list_all()

    if not candidates:

        st.warning(
            "Analyze a resume before running matching."
        )

        return

    candidate_map = {
        candidate["id"]: candidate
        for candidate in candidates
    }

    candidate_ids = list(candidate_map)

    active_id = st.session_state.get(
        "active_candidate_id"
    )

    default_index = (
        candidate_ids.index(active_id)
        if active_id in candidate_ids
        else 0
    )

    selected_id = st.selectbox(
        "Candidate profile",
        candidate_ids,
        index=default_index,

        format_func=lambda value: format_candidate(
            candidate_map[value]
        ),

        key="matching_candidate_selector"
    )

    top_k = st.slider(
        "Number of recommendations",
        min_value=5,
        max_value=30,
        value=10,
        step=5
    )

    statistics = service.get_statistics()

    if not statistics["matching_loaded"]:

        st.info(
            "The first matching request initializes "
            "the AI models. This can take several minutes. "
            "Subsequent requests reuse the loaded models."
        )

    if st.button(
        "Find matching jobs",
        type="primary"
    ):

        try:

            with st.spinner(
                "Running semantic retrieval and hybrid ranking..."
            ):

                response = service.match_candidate(
                    candidate_id=selected_id,
                    top_k=top_k
                )

            st.session_state[
                "latest_matching"
            ] = response

            st.success(
                "Matching completed successfully."
            )

        except Exception as error:

            display_error(error)

    response = st.session_state.get(
        "latest_matching"
    )

    if (
        response is not None
        and response["candidate_id"] == selected_id
    ):

        columns = st.columns(3)

        columns[0].metric(
            "Recommended jobs",
            len(response["results"])
        )

        columns[1].metric(
            "Retrieved jobs",
            response["statistics"].get(
                "retrieved_jobs", 0
            )
        )

        columns[2].metric(
            "Matching time",
            f"{response['matching_time_s']:.2f}s"
        )

        display_matches(
            response["results"]
        )

        st.download_button(
            "Export recommendations",

            data=json.dumps(
                response,
                ensure_ascii=False,
                indent=2
            ),

            file_name="smartcv_recommendations.json",

            mime="application/json"
        )


# ============================================================
# PAGE 5 — BENCHMARK
# ============================================================

def benchmark_page():

    page_header(
        "Scientific Benchmark",
        "Evaluation of lexical, semantic and hybrid algorithms"
    )

    initial_path = (
        ROOT_DIR
        / "reports/evaluation/matching_benchmark"
        / "candidates_100/seed_42"
        / "benchmark_results.csv"
    )

    final_path = (
        ROOT_DIR
        / "reports/evaluation/hybrid"
        / "final_test_results.csv"
    )

    report_path = (
        ROOT_DIR
        / "reports/evaluation/hybrid"
        / "hybrid_evaluation.json"
    )

    report = read_json(
        report_path
    )

    tabs = st.tabs([
        "Final evaluation",
        "Individual algorithms",
        "Optimized configuration"
    ])

    with tabs[0]:

        if not final_path.is_file():

            st.warning(
                "Final evaluation report not found."
            )

        else:

            frame = pd.read_csv(
                final_path
            )

            hybrid = frame[
                frame["algorithm"] == "hybrid"
            ]

            if not hybrid.empty:

                row = hybrid.iloc[0]

                columns = st.columns(3)

                columns[0].metric(
                    "Hybrid Precision@10",
                    f"{row['precision@10']:.2%}"
                )

                columns[1].metric(
                    "Hybrid NDCG@10",
                    f"{row['ndcg@10']:.4f}"
                )

                columns[2].metric(
                    "Hybrid Recall@20",
                    f"{row['recall@20']:.2%}"
                )

            metrics = [
                "precision@10",
                "recall@10",
                "mrr@10",
                "ndcg@10",
                "recall@20"
            ]

            selected_metric = st.selectbox(
                "Evaluation metric",
                metrics,
                index=3
            )

            chart = frame[[
                "algorithm",
                selected_metric
            ]].sort_values(
                selected_metric,
                ascending=False
            )

            st.bar_chart(
                chart.set_index("algorithm")
            )

            st.dataframe(
                frame[[
                    "algorithm",
                    *metrics
                ]],

                hide_index=True,

                use_container_width=True
            )

    with tabs[1]:

        if not initial_path.is_file():

            st.warning(
                "Initial benchmark report not found."
            )

        else:

            frame = pd.read_csv(
                initial_path
            )

            st.subheader(
                "Individual ranking quality"
            )

            st.bar_chart(
                frame.set_index("algorithm")[
                    ["ndcg@10", "mrr@10"]
                ]
            )

            st.subheader(
                "Average retrieval latency"
            )

            st.bar_chart(
                frame.set_index("algorithm")[
                    "mean_latency_ms"
                ]
            )

            st.caption(
                "Latency in milliseconds, measured "
                "on the synthetic evaluation corpus."
            )

            st.dataframe(
                frame,

                hide_index=True,

                use_container_width=True
            )

    with tabs[2]:

        config = load_config()

        weights = config.get_weights()

        st.bar_chart(
            pd.DataFrame({
                "Algorithm": list(weights),

                "Weight (%)": [
                    value * 100
                    for value in weights.values()
                ]
            }).set_index("Algorithm")
        )

        st.write(
            "RRF constant:",
            config.rrf_constant
        )

        st.write(
            "Retrieval depth:",
            config.retrieval_k
        )

        if report:

            st.write(
                "Tested configurations:",
                report.get(
                    "tested_configurations"
                )
            )

            st.write(
                "Held-out candidates:",
                len(
                    report.get(
                        "test_candidate_ids", []
                    )
                )
            )

            st.write(
                "Calibration candidates:",
                len(
                    report.get(
                        "calibration_candidate_ids", []
                    )
                )
            )

            st.write(
                "Candidate overlap:",
                report.get("candidate_overlap")
            )

    st.warning(
        "Evaluation uses synthetic relevance labels and "
        "annotated skills. Results are not evidence of "
        "real-world hiring accuracy."
    )


# ============================================================
# PAGE 6 — HISTORY
# ============================================================

def history_page(service):

    page_header(
        "History & Data Management",
        "Review previous analyses and manage local data"
    )

    tabs = st.tabs([
        "Matching history",
        "Stored candidate profiles"
    ])

    with tabs[0]:

        history = service.history.list_all(
            limit=100
        )

        if not history:

            st.info(
                "No matching sessions recorded."
            )

        else:

            history_map = {
                item["id"]: item
                for item in history
            }

            st.dataframe(
                pd.DataFrame(history),

                hide_index=True,

                use_container_width=True
            )

            history_id = st.selectbox(
                "Select matching session",
                list(history_map),

                format_func=lambda value: (
                    f"Session {value} — "
                    f"{history_map[value]['file_name']}"
                )
            )

            record = service.history.get(
                history_id
            )

            if record:

                display_matches(
                    record["results"]
                )

                if st.button(
                    "Delete matching session",
                    key="delete_history"
                ):

                    service.history.delete(
                        history_id
                    )

                    latest = st.session_state.get(
                        "latest_matching"
                    )

                    if (
                        latest
                        and latest.get("history_id") == history_id
                    ):

                        st.session_state.pop(
                            "latest_matching", None
                        )

                    st.rerun()

    with tabs[1]:

        candidates = service.candidates.list_all()

        if not candidates:

            st.info(
                "No candidate profiles stored."
            )

        else:

            st.dataframe(
                pd.DataFrame(candidates),

                hide_index=True,

                use_container_width=True
            )

            candidate_map = {
                item["id"]: item
                for item in candidates
            }

            candidate_id = st.selectbox(
                "Select a candidate to delete",
                list(candidate_map),

                format_func=lambda value: format_candidate(
                    candidate_map[value]
                ),

                key="delete_candidate_selector"
            )

            confirmation = st.checkbox(
                "I confirm deletion of this profile "
                "and its associated matching history."
            )

            if st.button(
                "Delete candidate",
                disabled=not confirmation
            ):

                service.candidates.delete(
                    candidate_id
                )

                for key in (
                    "active_candidate_id",
                    "latest_matching",
                    "cv_profile_selector",
                    "matching_candidate_selector"
                ):

                    st.session_state.pop(
                        key, None
                    )

                st.rerun()

        st.caption(
            "Deletion removes database records. "
            "It does not securely erase backups or "
            "all physical traces of previous data."
        )


# ============================================================
# SIDEBAR AND NAVIGATION
# ============================================================

with st.sidebar:

    st.title("🧠 SmartCV AI")

    st.caption(
        "AI Career Intelligence Platform"
    )

    st.divider()

    page = st.radio(
        "Workspace",

        [
            "Dashboard",
            "CV Analyzer",
            "Job Explorer",
            "Smart Matching",
            "Benchmark",
            "History"
        ],

        label_visibility="collapsed"
    )

    st.divider()

    st.markdown(
        "### Engine settings"
    )

    devices = (
        ["cuda", "cpu"]
        if torch.cuda.is_available()
        else ["cpu"]
    )

    device = st.selectbox(
        "Compute device",
        devices
    )

    backend = st.selectbox(
        "Vector backend",
        ["Qdrant", "NumPy"]
    )

    use_qdrant = (
        backend == "Qdrant"
    )

    st.caption(
        "Use NumPy if the local Qdrant "
        "container is unavailable."
    )

    if device == "cuda":

        st.caption(
            torch.cuda.get_device_name(0)
        )

    st.divider()

    st.caption(
        "SmartCV AI · Local MVP"
    )


# Release the previous cached engine before changing
# compute settings to avoid holding several large models.

current_settings = (
    device,
    use_qdrant
)

previous_settings = st.session_state.get(
    "engine_settings"
)

if (
    previous_settings is not None
    and previous_settings != current_settings
):

    get_service.clear()

    st.session_state.pop(
        "latest_matching", None
    )

st.session_state[
    "engine_settings"
] = current_settings


# ============================================================
# APPLICATION ROUTER
# ============================================================

try:

    service = get_service(
        device,
        use_qdrant
    )

    if page == "Dashboard":

        dashboard_page(service)

    elif page == "CV Analyzer":

        cv_analyzer_page(service)

    elif page == "Job Explorer":

        job_explorer_page(service)

    elif page == "Smart Matching":

        matching_page(service)

    elif page == "Benchmark":

        benchmark_page()

    elif page == "History":

        history_page(service)

except Exception as error:

    display_error(error)
