
import json
import math

from .matching_models import (
    MatchingWeights,
    MatchingResult
)


class JaccardMatcher:

    def __init__(self, weights=None):

        self.weights = (
            weights
            if weights is not None
            else MatchingWeights()
        )

        self.validate_weights()

    def validate_weights(self):

        values = [
            self.weights.required,
            self.weights.preferred,
            self.weights.unspecified,
            self.weights.candidate_only
        ]

        if any(
            not math.isfinite(value) or value <= 0
            for value in values
        ):

            raise ValueError(
                "Matching weights must be finite "
                "and strictly positive."
            )

    @staticmethod
    def index_skills(skills):

        indexed = {}

        for skill in skills:

            skill_id = skill.get("id")

            if not isinstance(skill_id, str):

                continue

            if not skill_id.strip():

                continue

            indexed[skill_id] = {
                "id": skill_id,
                "label": skill.get("label", skill_id)
            }

        return indexed

    def get_candidate_skills(self, profile):

        skills = self.index_skills(
            profile.get("skills", [])
        )

        excluded_ids = set()

        for category in [
            "negated_skills",
            "conflicting_skills"
        ]:

            excluded_ids.update(
                self.index_skills(
                    profile.get(category, [])
                )
            )

        return {
            skill_id: skill
            for skill_id, skill in skills.items()
            if skill_id not in excluded_ids
        }

    def get_job_skills(self, profile):

        required = self.index_skills(
            profile.get("required_skills", [])
        )

        preferred = self.index_skills(
            profile.get("preferred_skills", [])
        )

        unspecified = self.index_skills(
            profile.get("unspecified_skills", [])
        )

        conflicting = self.index_skills(
            profile.get("conflicting_skills", [])
        )

        # Protect against inconsistent categories.
        excluded = set(conflicting)

        excluded.update(
            set(required) & set(preferred)
        )

        required = {
            skill_id: skill
            for skill_id, skill in required.items()
            if skill_id not in excluded
        }

        preferred = {
            skill_id: skill
            for skill_id, skill in preferred.items()
            if skill_id not in excluded
        }

        unspecified = {
            skill_id: skill
            for skill_id, skill in unspecified.items()
            if (
                skill_id not in excluded
                and skill_id not in required
                and skill_id not in preferred
            )
        }

        return required, preferred, unspecified

    @staticmethod
    def calculate_jaccard(first, second):

        first = set(first)
        second = set(second)

        union = first | second

        if not union:

            return None

        intersection = first & second

        return len(intersection) / len(union)

    @staticmethod
    def calculate_coverage(candidate, required):

        candidate = set(candidate)
        required = set(required)

        if not required:

            return None

        return len(
            candidate & required
        ) / len(required)

    @staticmethod
    def calculate_weighted_jaccard(
        candidate,
        job_weights,
        candidate_only_weight
    ):

        candidate = set(candidate)

        job = set(job_weights)

        union = candidate | job

        if not union:

            return None

        intersection = candidate & job

        intersection_weight = sum(
            job_weights[skill_id]
            for skill_id in intersection
        )

        union_weight = sum(
            job_weights.get(
                skill_id,
                candidate_only_weight
            )
            for skill_id in union
        )

        return intersection_weight / union_weight

    @staticmethod
    def calculate_weighted_coverage(
        candidate,
        job_weights
    ):

        if not job_weights:

            return None

        candidate = set(candidate)

        total_weight = sum(
            job_weights.values()
        )

        matched_weight = sum(
            weight
            for skill_id, weight in job_weights.items()
            if skill_id in candidate
        )

        return matched_weight / total_weight

    def match(
        self,
        candidate_profile,
        job_profile
    ):

        candidate = self.get_candidate_skills(
            candidate_profile
        )

        (
            required,
            preferred,
            unspecified
        ) = self.get_job_skills(job_profile)

        job = {
            **required,
            **preferred,
            **unspecified
        }

        candidate_ids = set(candidate)
        job_ids = set(job)

        result = MatchingResult(
            candidate_skill_count=len(candidate_ids),
            job_skill_count=len(job_ids)
        )

        if not candidate_ids:

            result.warnings.append(
                "No eligible candidate skills detected"
            )

        if not job_ids:

            result.warnings.append(
                "No eligible job skills detected"
            )

        if not required:

            result.warnings.append(
                "No explicit required skills detected"
            )

        if job_profile.get("conflicting_skills"):

            result.warnings.append(
                "Conflicting job skills were excluded"
            )

        if candidate_profile.get("conflicting_skills"):

            result.warnings.append(
                "Conflicting candidate skills were excluded"
            )

        job_weights = {}

        for skill_id in required:

            job_weights[skill_id] = (
                self.weights.required
            )

        for skill_id in preferred:

            job_weights[skill_id] = (
                self.weights.preferred
            )

        for skill_id in unspecified:

            job_weights[skill_id] = (
                self.weights.unspecified
            )

        result.jaccard_score = (
            self.calculate_jaccard(
                candidate_ids,
                job_ids
            )
        )

        result.weighted_jaccard_score = (
            self.calculate_weighted_jaccard(
                candidate_ids,
                job_weights,
                self.weights.candidate_only
            )
        )

        result.coverage_score = (
            self.calculate_coverage(
                candidate_ids,
                job_ids
            )
        )

        result.weighted_coverage_score = (
            self.calculate_weighted_coverage(
                candidate_ids,
                job_weights
            )
        )

        result.required_coverage = (
            self.calculate_coverage(
                candidate_ids,
                required
            )
        )

        result.preferred_coverage = (
            self.calculate_coverage(
                candidate_ids,
                preferred
            )
        )

        result.unspecified_coverage = (
            self.calculate_coverage(
                candidate_ids,
                unspecified
            )
        )

        matched_ids = candidate_ids & job_ids

        for skill_id in sorted(matched_ids):

            if skill_id in required:

                requirement_type = "required"

            elif skill_id in preferred:

                requirement_type = "preferred"

            else:

                requirement_type = "unspecified"

            result.matched_skills.append({
                "id": skill_id,
                "candidate_label":
                    candidate[skill_id]["label"],
                "job_label":
                    job[skill_id]["label"],
                "requirement_type":
                    requirement_type,
                "weight":
                    job_weights[skill_id]
            })

        result.missing_required_skills = [
            required[skill_id]
            for skill_id in sorted(
                set(required) - candidate_ids
            )
        ]

        result.missing_preferred_skills = [
            preferred[skill_id]
            for skill_id in sorted(
                set(preferred) - candidate_ids
            )
        ]

        result.missing_unspecified_skills = [
            unspecified[skill_id]
            for skill_id in sorted(
                set(unspecified) - candidate_ids
            )
        ]

        result.additional_candidate_skills = [
            candidate[skill_id]
            for skill_id in sorted(
                candidate_ids - job_ids
            )
        ]

        return result


def make_skills(*names):

    return [
        {
            "id": f"demo:{name.casefold()}",
            "label": name
        }
        for name in names
    ]


def main():

    candidate = {
        "skills": make_skills(
            "Java",
            "Python",
            "SQL",
            "Docker",
            "React",
            "Git"
        )
    }

    job = {
        "required_skills": make_skills(
            "Java",
            "SQL",
            "Kubernetes"
        ),

        "preferred_skills": make_skills(
            "Docker"
        ),

        "unspecified_skills": make_skills(
            "AWS"
        )
    }

    matcher = JaccardMatcher()

    result = matcher.match(
        candidate,
        job
    )

    print(
        json.dumps(
            result.to_dict(),
            ensure_ascii=False,
            indent=4
        )
    )


if __name__ == "__main__":
    main()
