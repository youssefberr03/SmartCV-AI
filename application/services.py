
import hashlib
import threading
import time

from pathlib import Path
from dataclasses import asdict

import fitz

from langdetect import (
    detect,
    DetectorFactory,
    LangDetectException
)

from .database import Database

from .repositories import (
    CandidateRepository,
    JobRepository,
    HistoryRepository
)

from ai_engine.preprocessing.text_cleaner import (
    TextCleaner
)

from ai_engine.nlp.candidate_extractor import (
    CandidateExtractor
)

from ai_engine.matching.hybrid_matcher import (
    HybridMatcher
)

from ai_engine.matching.hybrid_ranker import (
    load_config
)

from ai_engine.matching.tfidf_ranker import (
    prepare_candidate_text
)

from ai_engine.recommendations.recommendation_engine import (
    RecommendationEngine
)


DetectorFactory.seed = 42


class ApplicationService:

    MAX_FILE_SIZE = 20 * 1024 * 1024

    MAX_PAGES = 30

    def __init__(
        self,
        device="cpu",
        use_qdrant=True,
        database_path=None
    ):

        self.database = (
            Database(database_path)
            if database_path is not None
            else Database()
        )

        self.database.initialize()

        self.candidates = CandidateRepository(
            self.database
        )

        self.jobs = JobRepository(
            self.database
        )

        self.history = HistoryRepository(
            self.database
        )

        self.device = device

        self.use_qdrant = use_qdrant

        self.cleaner = TextCleaner()

        self._extractor = None

        self._matcher = None

        self.recommender = RecommendationEngine()

        self._lock = threading.RLock()

    @property
    def extractor(self):

        with self._lock:

            if self._extractor is None:

                print(
                    "Loading NLP components..."
                )

                self._extractor = CandidateExtractor()

            return self._extractor

    @property
    def matcher(self):

        with self._lock:

            if self._matcher is None:

                print(
                    "Loading hybrid matching models..."
                )

                self._matcher = HybridMatcher(
                    config=load_config(),
                    device=self.device,
                    use_qdrant=self.use_qdrant
                )

            return self._matcher

    def warmup(self):

        _ = self.extractor

        _ = self.matcher

    def extract_pdf(self, file_bytes):

        if not file_bytes:

            raise ValueError(
                "The uploaded file is empty."
            )

        if len(file_bytes) > self.MAX_FILE_SIZE:

            raise ValueError(
                "The PDF exceeds the 20 MB limit."
            )

        try:

            document = fitz.open(
                stream=file_bytes,
                filetype="pdf"
            )

        except Exception as error:

            raise ValueError(
                "The uploaded PDF could not be opened."
            ) from error

        with document:

            if document.needs_pass:

                raise ValueError(
                    "Password-protected PDF files "
                    "are not supported."
                )

            if document.page_count > self.MAX_PAGES:

                raise ValueError(
                    "The PDF exceeds the 30-page limit."
                )

            pages = [
                page.get_text(
                    "text",
                    sort=True
                )
                for page in document
            ]

        text = "\n\n".join(pages).strip()

        if not text:

            raise ValueError(
                "No selectable text was found. "
                "Scanned PDFs require OCR."
            )

        return text

    @staticmethod
    def detect_language(text):

        try:

            language = detect(text)

        except LangDetectException as error:

            raise ValueError(
                "Could not detect the CV language."
            ) from error

        if language not in {"en", "fr"}:

            raise ValueError(
                "Only English and French CVs "
                "are currently supported."
            )

        return language

    def analyze_cv(
        self,
        file_name,
        file_bytes,
        language=None
    ):

        start_time = time.perf_counter()

        file_name = Path(file_name).name

        if not file_name.lower().endswith(".pdf"):

            raise ValueError(
                "Only PDF files are supported."
            )

        if len(file_bytes) > self.MAX_FILE_SIZE:

            raise ValueError(
                "File size exceeds the allowed limit."
            )

        file_hash = hashlib.sha256(
            file_bytes
        ).hexdigest()

        existing = self.candidates.find_by_hash(
            file_hash
        )

        if existing is not None and (
            language is None
            or existing["language"] == language
        ):

            return {
                "candidate_id": existing["id"],

                "file_name": existing["file_name"],

                "language": existing["language"],

                "profile": existing["profile"],

                "cached": True,

                "execution_time_s": round(
                    time.perf_counter() - start_time,
                    4
                )
            }

        raw_text = self.extract_pdf(
            file_bytes
        )

        cleaned_text = self.cleaner.clean(
            raw_text
        ).cleaned_text

        if not cleaned_text.strip():

            raise ValueError(
                "No usable text remains after cleaning."
            )

        if language is None:

            language = self.detect_language(
                cleaned_text
            )

        elif language not in {"en", "fr"}:

            raise ValueError(
                "Unsupported language."
            )

        with self._lock:

            profile = self.extractor.extract(
                cleaned_text,
                language=language
            )

        if hasattr(profile, "to_dict"):

            profile = profile.to_dict()

        candidate_id = self.candidates.save(
            file_name=file_name,

            file_hash=file_hash,

            language=language,

            cleaned_text=cleaned_text,

            profile=profile
        )

        return {
            "candidate_id": candidate_id,

            "file_name": file_name,

            "language": language,

            "profile": profile,

            "cached": False,

            "execution_time_s": round(
                time.perf_counter() - start_time,
                4
            )
        }

    def match_candidate(
        self,
        candidate_id,
        top_k=10
    ):

        if not 1 <= top_k <= 50:

            raise ValueError(
                "top_k must be between 1 and 50."
            )

        candidate = self.candidates.get(
            candidate_id
        )

        if candidate is None:

            raise ValueError(
                "Candidate not found."
            )

        start_time = time.perf_counter()

        prepared_text = prepare_candidate_text(
            candidate["cleaned_text"],
            candidate["language"]
        )

        with self._lock:

            matcher = self.matcher

            matching_start = time.perf_counter()

            results = matcher.rank(
                prepared_text,
                candidate["profile"],
                top_k=top_k
            )

            results = self.recommender.enrich(
                candidate["profile"],
                results
            )

            statistics = dict(
                matcher.last_statistics
            )

            config = asdict(
                matcher.config
            )

        serialized_results = [
            result.to_dict()
            for result in results
        ]

        matching_time = (
            time.perf_counter()
            - matching_start
        )

        history_id = self.history.save(
            candidate_id=candidate_id,

            results=serialized_results,

            config=config,

            execution_time=matching_time
        )

        return {
            "candidate_id": candidate_id,

            "history_id": history_id,

            "results": serialized_results,

            "statistics": statistics,

            "matching_time_s": round(
                matching_time,
                4
            ),

            "execution_time_s": round(
                time.perf_counter() - start_time,
                4
            )
        }

    def get_statistics(self):

        return {
            **self.database.get_statistics(),

            "device": self.device,

            "vector_backend": (
                "qdrant"
                if self.use_qdrant
                else "numpy"
            ),

            "nlp_loaded": (
                self._extractor is not None
            ),

            "matching_loaded": (
                self._matcher is not None
            )
        }
