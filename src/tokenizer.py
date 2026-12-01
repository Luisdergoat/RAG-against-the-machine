import re

# Suffixes removed by the light stemmer, longest first, so that "formats",
# "formatting" and "formatted" all end up as the same token.
SUFFIXES = (
    "ations", "ation", "ings", "ing", "ies", "ers", "er", "es", "ed", "s",
    "ly",
)

# Words that appear in almost every question but say nothing about where
# the answer is. They are only removed from questions, never from chunks.
STOPWORDS = frozenset(
    "a an the of in on for to and or is are be with by how what which where "
    "when why who do does did you i can should vllm it its from that this "
    "as at use used using".split()
)


def stem(word: str) -> str:
    for suffix in SUFFIXES:
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            word = word[:-len(suffix)]
            if suffix == "ies":
                word += "y"
            break
    return word


def tokenize(text: str) -> list[str]:
    tokens = []
    tokens = re.findall(r"[A-Za-z0-9_]+", text)

    temp = []
    for word in tokens:
        hit = re.search(r"_", word)
        if hit:
            sub_tokens = re.split(r"_+", word)
            temp.append(word)
            for sub_token in sub_tokens:
                if sub_token:
                    temp.append(sub_token)
        else:
            temp.append(word)

    result = []
    pattern = r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+"
    for token in temp:
        if "_" in token:
            result.append(token)
            continue
        sub_tokens = re.findall(pattern, token)
        if len(sub_tokens) > 1:
            result.append(token)
        for sub_token in sub_tokens:
            result.append(sub_token)

    for i in range(len(result)):
        result[i] = stem(result[i].lower())

    return result


def tokenize_query(query: str) -> list[str]:
    tokens = tokenize(query)
    filtered = [token for token in tokens if token not in STOPWORDS]
    return filtered if filtered else tokens
