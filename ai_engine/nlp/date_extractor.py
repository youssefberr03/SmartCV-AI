
import re
import unicodedata

from datetime import date

from .profile_models import DateRange


class DateExtractor:

    MONTHS = {
        "january": 1, "jan": 1,
        "janvier": 1, "janv": 1,

        "february": 2, "feb": 2,
        "fevrier": 2, "fevr": 2, "fev": 2,

        "march": 3, "mar": 3, "mars": 3,

        "april": 4, "apr": 4,
        "avril": 4, "avr": 4,

        "may": 5, "mai": 5,

        "june": 6, "jun": 6, "juin": 6,

        "july": 7, "jul": 7,
        "juillet": 7, "juil": 7,

        "august": 8, "aug": 8, "aout": 8,

        "september": 9, "sep": 9,
        "sept": 9, "septembre": 9,

        "october": 10, "oct": 10,
        "octobre": 10,

        "november": 11, "nov": 11,
        "novembre": 11,

        "december": 12, "dec": 12,
        "decembre": 12
    }

    CURRENT_TERMS = {
        "present",
        "current",
        "now",
        "today",
        "aujourd'hui",
        "actuellement",
        "en cours",
        "a ce jour"
    }

    def __init__(self, reference_date=None):

        self.reference_date = (
            reference_date or date.today()
        )

        months = "|".join(
            sorted(
                self.MONTHS,
                key=len,
                reverse=True
            )
        )

        year = r"(?:19\d{2}|20\d{2})"

        self.date_pattern = (
            rf"(?:(?:{months})\.?\s+{year}"
            rf"|(?:0?[1-9]|1[0-2])[/.-]{year}"
            rf"|{year}-(?:0[1-9]|1[0-2])"
            rf"|{year})"
        )

        current = "|".join(
            re.escape(term)
            for term in sorted(
                self.CURRENT_TERMS,
                key=len,
                reverse=True
            )
        )

        self.range_pattern = re.compile(
            rf"(?<!\w)"
            rf"(?P<start>{self.date_pattern})"
            rf"\s*(?:-|to\b|until\b|a\b|jusqu'a)\s*"
            rf"(?P<end>{self.date_pattern}|{current})"
            rf"(?!\w)",
            re.IGNORECASE
        )

    @staticmethod
    def normalize_text(text):

        text = unicodedata.normalize("NFD", text)

        text = "".join(
            char for char in text
            if not unicodedata.combining(char)
        )

        return (
            text.casefold()
            .replace("–", "-")
            .replace("—", "-")
            .replace("’", "'")
        )

    def parse_date(self, value):

        value = self.normalize_text(value).strip()

        if value in self.CURRENT_TERMS:
            return None, "current"

        if re.fullmatch(r"\d{4}", value):
            return value, "year"

        match = re.fullmatch(
            r"(\d{4})-(\d{2})",
            value
        )

        if match:
            year, month = map(int, match.groups())

            if 1 <= month <= 12:
                return f"{year:04d}-{month:02d}", "month"

        match = re.fullmatch(
            r"(\d{1,2})[/.-](\d{4})",
            value
        )

        if match:
            month, year = map(int, match.groups())

            if 1 <= month <= 12:
                return f"{year:04d}-{month:02d}", "month"

        match = re.fullmatch(
            r"([a-z]+)\.?\s+(\d{4})",
            value
        )

        if match:
            month_name, year = match.groups()

            month = self.MONTHS.get(month_name)

            if month is not None:
                return f"{int(year):04d}-{month:02d}", "month"

        return None, "unknown"

    @staticmethod
    def month_index(value):

        year, month = map(int, value.split("-"))

        return year * 12 + month - 1

    def calculate_duration(
        self,
        start,
        end,
        start_precision,
        end_precision
    ):

        if start is None or end is None:
            return None

        if (
            start_precision != "month"
            or end_precision != "month"
        ):
            return None

        start_index = self.month_index(start)
        end_index = self.month_index(end)

        if end_index < start_index:
            return None

        return end_index - start_index + 1

    def extract(self, text):

        normalized = self.normalize_text(text)

        ranges = []

        reference_month = (
            self.reference_date.strftime("%Y-%m")
        )

        for match in self.range_pattern.finditer(
            normalized
        ):

            start, start_precision = self.parse_date(
                match.group("start")
            )

            end, end_precision = self.parse_date(
                match.group("end")
            )

            is_current = end_precision == "current"

            if start is None:
                continue

            if not is_current and end is None:
                continue

            effective_end = end
            effective_precision = end_precision

            if is_current:

                effective_end = reference_month
                effective_precision = "month"

            if int(start[:4]) > self.reference_date.year:
                continue

            if (
                start_precision == "month"
                and start > reference_month
            ):
                continue

            if effective_end is not None:

                if int(effective_end[:4]) < int(start[:4]):
                    continue

                if int(effective_end[:4]) > self.reference_date.year:
                    continue

                if (
                    effective_precision == "month"
                    and effective_end > reference_month
                ):
                    continue

                if (
                    start_precision == "month"
                    and effective_precision == "month"
                    and effective_end < start
                ):
                    continue

            duration = self.calculate_duration(
                start,
                effective_end,
                start_precision,
                effective_precision
            )

            ranges.append(
                DateRange(
                    start_date=start,
                    end_date=end,
                    is_current=is_current,
                    duration_months=duration,
                    raw_text=match.group(0),
                    start_precision=start_precision,
                    end_precision=end_precision
                )
            )

        return ranges

    def calculate_total_experience(self, ranges):

        intervals = []

        for period in ranges:

            if period.start_precision != "month":
                continue

            end = period.end_date

            if period.is_current:
                end = self.reference_date.strftime("%Y-%m")

            elif period.end_precision != "month":
                continue

            if end is None:
                continue

            start_index = self.month_index(
                period.start_date
            )

            end_index = self.month_index(end)

            if end_index < start_index:
                continue

            intervals.append(
                (start_index, end_index + 1)
            )

        if not intervals:
            return None

        intervals.sort()

        # Merge overlapping professional periods.
        merged = [list(intervals[0])]

        for start, end in intervals[1:]:

            previous = merged[-1]

            if start <= previous[1]:
                previous[1] = max(previous[1], end)

            else:
                merged.append([start, end])

        return sum(
            end - start
            for start, end in merged
        )
