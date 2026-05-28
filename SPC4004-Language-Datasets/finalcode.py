import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("spotify_titles.csv")

print("Original dataset size:", len(df))

# Cleaning
df = df.drop_duplicates(subset="Title")
df = df.dropna(subset=["Title"])
df = df[df["Title"].str.len() >= 2]
df["Title"] = df["Title"].str.strip()
df = df[df["Title"].apply(lambda x: any(c.isalpha() for c in x))]

print("Cleaned dataset size:", len(df))


# Feautres

def letter_stylisation(title):

    words = title.split()

    if title == title.lower() and " " not in title and len(title) > 10:
        return True

    if len(words) > 1 and title == title.lower():
        return True

    if title.isupper():
        return True

    return False


def expressive_punctuation(title):

    if "!" in title or "?" in title or "..." in title:
        return True
    return False


def texting_conventions(title):
    if len(title) > 10 and " " not in title:
        return True
    texting_words = [
        "gonna", "wanna", "gotta", "tryna",
        "lol", "omg", "idk", "stfu",
        "brb", "smh", "u", "4ever", "wtf"
    ]

    words = title.lower().split()

    for word in words:
        if word in texting_words:
            return True

    if " 2 " in " " + title + " " or " 4 " in " " + title + " ":
        return True

    return False


def conversational_phrasing(title):
    conversational_words = [
        "i", "me", "my", "you", "we",
        "what", "why", "how",
        "don't", "cant", "can't",
        "wanna", "gonna"
    ]
    
    words = title.lower().split()

    for word in words:
        if word in conversational_words:
            return True
    
    return False


# Applying features
df["letter_stylisation"] = df["Title"].apply(letter_stylisation)
df["expressive_punctuation"] = df["Title"].apply(expressive_punctuation)
df["texting_conventions"] = df["Title"].apply(texting_conventions)
df["conversational_phrasing"] = df["Title"].apply(conversational_phrasing)


# Results
feature_cols = [
    "letter_stylisation",
    "expressive_punctuation",
    "texting_conventions",
    "conversational_phrasing"
]

counts = df[feature_cols].sum()
print("\nFeature counts:")
print(counts)

percentages = (counts / len(df) * 100).round(1)
print("\nPercentages (%):")
print(percentages)


# Example titles
classified = df[df[feature_cols].any(axis=1)]
print("\nExample classified titles:")
print(classified[["Title"] + feature_cols].head(10))

#Graph
labels = ["Stylisation", "Punctuation", "Texting", "Conversational"]

plt.bar(labels, percentages, color='lightblue')
plt.ylabel("Percentage (%)")
plt.title("Informal Linguistic Features")
plt.savefig("chart.png")

print("\nDone.")