import math
from collections import Counter

FEATURE_NAMES = [
    "len_url", "len_body",
    "url_count_sq", "url_count_dq", "url_count_sc", "url_count_eq", "url_count_op", "url_count_cp",
    "body_count_sq", "body_count_dq", "body_count_sc", "body_count_eq", "body_count_op", "body_count_cp",
    "url_count_digits", "url_count_letters",
    "url_entropy", "body_entropy",
    "has_sql_keyword", "count_dash_dash", "count_comment", "count_at_at", "count_char_exec"
]

SQL_KEYWORDS = ["select", "union", "or", "and", "drop", "insert", "delete"]


def _entropy(s: str):
    if not s:
        return 0.0

    counts = Counter(s)
    length = len(s)

    return -sum((count / length) * math.log2(count / length) for count in counts.values())

def _count_ld(s: str):

    letters = sum(1 for i in s if i.isalpha())
    digits  = sum(1 for i in s if i.isdigit())

    return letters, digits

def extract_features(url: str, body: str) -> list[float]:
    url  = url  or ""
    body = body or ""

    combined_text = (url + " " + body).lower()

    letters_u, digits_u = _count_ld(url)

    features = [
        float(len(url)),
        float(len(body)),

        ## Спецсимволы ##

        float(url.count("'")), float(url.count('"')), float(url.count(';')),
        float(url.count('=')), float(url.count('(')), float(url.count(')')),

        float(body.count("'")), float(body.count('"')), float(body.count(';')),
        float(body.count('=')), float(body.count('(')), float(body.count(')')),

        ## Спецсимволы ##

        float(digits_u), float(letters_u),

        _entropy(url), _entropy(body),
        # SQL паттерны
        float(any(kw in combined_text for kw in SQL_KEYWORDS)),

        float(combined_text.count("--")),
        float(combined_text.count("/*") + combined_text.count("*/")),
        float(combined_text.count("@@")),
        float(combined_text.count("char(") + combined_text.count("exec"))

    ]
    return features



if __name__ == "__main__":
    test_url = "http://localhost:8080/api/users?id=1' OR '1'='1"
    test_body = "username=admin&password=' OR 1=1 --"
    vec = extract_features(test_url, test_body)
    print(f"Признаков: {len(vec)}")
    print(f"Вектор: {vec}")

