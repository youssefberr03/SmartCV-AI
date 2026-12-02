
class RecommendationEngine:

    @staticmethod
    def get_skill_labels(
        skills,
        key="label"
    ):

        labels = []

        for skill in skills:

            label = (
                skill.get(key)
                or skill.get("job_label")
                or skill.get("candidate_label")
                or skill.get("id")
            )

            if label and label not in labels:

                labels.append(label)

        return labels

    @staticmethod
    def evaluate_experience(
        candidate,
        match
    ):

        required = (
            match.minimum_experience_years
        )

        candidate_years = candidate.get(
            "total_experience_years"
        )

        if required is None:

            return {
                "status": "not_specified",
                "message": (
                    "No unambiguous minimum "
                    "experience requirement was extracted."
                )
            }

        if candidate_years is None:

            return {
                "status": "unknown",
                "message": (
                    "Candidate experience could "
                    "not be calculated reliably."
                )
            }

        gap = max(
            0.0,
            required - candidate_years
        )

        return {
            "status": "review_required",

            "candidate_estimated_years": (
                candidate_years
            ),

            "required_years": required,

            "estimated_gap_years": round(gap, 2),

            "message": (
                "Compare relevant professional "
                "experience manually. Total experience "
                "does not prove role-specific experience."
            )
        }

    def generate(
        self,
        candidate,
        match
    ):

        matched = self.get_skill_labels(
            match.matched_skills
        )

        missing_required = self.get_skill_labels(
            match.missing_required_skills
        )

        missing_preferred = self.get_skill_labels(
            match.missing_preferred_skills
        )

        strengths = []

        gaps = []

        actions = []

        if matched:

            strengths.append(
                "Extracted skills overlap with "
                "the job requirements: "
                + ", ".join(matched[:8])
            )

            actions.append(
                "Highlight documented experience "
                "using these skills when relevant."
            )

        if missing_required:

            gaps.append(
                "Required skills not detected "
                "in the candidate profile: "
                + ", ".join(missing_required[:8])
            )

            actions.append(
                "Verify whether you genuinely possess "
                "these skills before adding them to your CV."
            )

        if missing_preferred:

            gaps.append(
                "Preferred skills not detected: "
                + ", ".join(missing_preferred[:8])
            )

        if match.required_coverage is None:

            assessment = (
                "insufficient_requirement_data"
            )

        elif match.required_coverage >= 0.8:

            assessment = "strong_skill_overlap"

        elif match.required_coverage >= 0.5:

            assessment = "partial_skill_overlap"

        else:

            assessment = "limited_skill_overlap"

        experience = self.evaluate_experience(
            candidate,
            match
        )

        actions.append(
            "Review the complete job description, "
            "education requirements and experience "
            "expectations before applying."
        )

        return {
            "assessment": assessment,

            "strengths": strengths,

            "skill_gaps": gaps,

            "experience": experience,

            "suggested_actions": actions,

            "algorithm_agreement": len(
                match.algorithm_ranks
            ),

            "disclaimer": (
                "This recommendation is based on "
                "automatically extracted information "
                "and ranking signals. It is not a hiring "
                "probability or eligibility decision."
            )
        }

    def enrich(
        self,
        candidate,
        matches
    ):

        for match in matches:

            match.recommendation = self.generate(
                candidate,
                match
            )

        return matches
