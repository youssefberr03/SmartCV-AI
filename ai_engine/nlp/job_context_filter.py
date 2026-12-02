
import re
import unicodedata

from dataclasses import dataclass


@dataclass(frozen=True)
class JobContextDecision:

    accepted: bool
    reason: str


class JobContextFilter:

    DISCRIMINATION_PATTERN = re.compile(
        r"\b(?:"
        r"equal opportunity employer|"
        r"equal employment opportunity|"
        r"without regard to|"
        r"without discrimination|"
        r"does not discriminate|"
        r"do not discriminate|"
        r"prohibits discrimination|"
        r"protected by .*? law|"
        r"protected characteristic|"
        r"sans discrimination|"
        r"egalite des chances"
        r")\b"
    )

    RECRUITMENT_PATTERN = re.compile(
        r"\b(?:"
        r"reasonable accommodation|"
        r"job application process|"
        r"job seekers|"
        r"external applicant faq|"
        r"accommodation to complete|"
        r"accommodation for any part|"
        r"applying for this position|"
        r"recruitment process|"
        r"processus de recrutement|"
        r"processus de candidature"
        r")\b"
    )

    HISTORY_PATTERN = re.compile(
        r"\b(?:"
        r"criminal history|"
        r"medical history|"
        r"health history|"
        r"family history|"
        r"social history|"
        r"academic history|"
        r"employment history|"
        r"work history|"
        r"credit history|"
        r"rich history|"
        r"history of spaceflight|"
        r"patient history"
        r")\b"
    )

    LESS_TECH_PATTERN = re.compile(
        r"\b(?:"
        r"css|scss|sass|"
        r"stylesheet|stylesheets|"
        r"preprocessor|"
        r"frontend|front-end|"
        r"bootstrap"
        r")\b"
    )

    LESS_COMPARISON_PATTERN = re.compile(
        r"\b(?:"
        r"less than|"
        r"less time|"
        r"less technical|"
        r"more or less|"
        r"less experienced|"
        r"less expensive|"
        r"less likely"
        r")\b"
    )

    ENERGY_PATTERN = re.compile(
        r"\b(?:"
        r"high energy|"
        r"positive energy|"
        r"bring energy|"
        r"full of energy"
        r")\b"
    )

    COMPENSATION_PATTERN = re.compile(
        r"\b(?:"
        r"annual bonus|"
        r"salary range|"
        r"base salary|"
        r"compensation|"
        r"paid time off|"
        r"vacation policy|"
        r"remuneration"
        r")\b"
    )

    @staticmethod
    def normalize(text):

        text = unicodedata.normalize("NFKD", text)

        return "".join(
            char for char in text
            if not unicodedata.combining(char)
        ).casefold()

    def classify(
        self,
        label,
        mention_text,
        context
    ):

        skill = self.normalize(label).strip()
        normalized = self.normalize(context)

        # Remove administrative discrimination clauses.
        if self.DISCRIMINATION_PATTERN.search(
            normalized
        ):

            return JobContextDecision(
                accepted=False,
                reason="discrimination_clause"
            )

        # Remove recruitment assistance boilerplate.
        if self.RECRUITMENT_PATTERN.search(
            normalized
        ):

            return JobContextDecision(
                accepted=False,
                reason="recruitment_boilerplate"
            )

        # LESS: CSS language versus English comparison.
        if skill == "less":

            if self.LESS_COMPARISON_PATTERN.search(
                normalized
            ):

                return JobContextDecision(
                    accepted=False,
                    reason="less_comparative_word"
                )

            if self.LESS_TECH_PATTERN.search(
                normalized
            ):

                return JobContextDecision(
                    accepted=True,
                    reason="less_css_context"
                )

            if mention_text not in {"LESS", "Less.js", "less.js"}:

                return JobContextDecision(
                    accepted=False,
                    reason="ambiguous_less"
                )

        # History as a discipline versus a record.
        if skill == "history":

            if self.HISTORY_PATTERN.search(
                normalized
            ):

                return JobContextDecision(
                    accepted=False,
                    reason="history_record_context"
                )

        # Energy as knowledge versus personality.
        if skill == "energy":

            if self.ENERGY_PATTERN.search(
                normalized
            ):

                return JobContextDecision(
                    accepted=False,
                    reason="energy_personality_context"
                )

        # Company policies mentioned in compensation.
        if skill == "company policies":

            if self.COMPENSATION_PATTERN.search(
                normalized
            ):

                return JobContextDecision(
                    accepted=False,
                    reason="compensation_policy_context"
                )

        return JobContextDecision(
            accepted=True,
            reason="valid_job_context"
        )
