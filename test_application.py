
import json

from pathlib import Path

from application.services import (
    ApplicationService
)


def main():

    service = ApplicationService(
        device="cuda",
        use_qdrant=True
    )

    print("\nDATABASE STATISTICS")

    print(
        json.dumps(
            service.get_statistics(),
            indent=4
        )
    )

    print("\nSEARCHING ACCOUNTING JOBS")

    jobs = service.jobs.search(
        keyword="accountant",
        limit=5
    )

    for job in jobs:

        print(
            job["job_title"],
            "|",
            job["company"]
        )

    pdf_path = Path(
        "data/raw/resumes/data/data/"
        "ACCOUNTANT/10554236.pdf"
    )

    if not pdf_path.is_file():

        print(
            f"Test PDF not found: {pdf_path}"
        )

        return

    print("\nANALYZING CV")

    analysis = service.analyze_cv(
        file_name=pdf_path.name,

        file_bytes=pdf_path.read_bytes(),

        language="en"
    )

    profile = analysis["profile"]

    print(
        json.dumps(
            {
                "candidate_id":
                    analysis["candidate_id"],

                "language":
                    analysis["language"],

                "skills":
                    len(profile.get("skills", [])),

                "experiences":
                    len(profile.get("experiences", [])),

                "education":
                    len(profile.get("education", [])),

                "cached":
                    analysis["cached"],

                "execution_time_s":
                    analysis["execution_time_s"]
            },
            indent=4
        )
    )

    print("\nAPPLICATION STATISTICS")

    print(
        json.dumps(
            service.get_statistics(),
            indent=4
        )
    )

    print("\nAPPLICATION TEST COMPLETED")


if __name__ == "__main__":

    main()
