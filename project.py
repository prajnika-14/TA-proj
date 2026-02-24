# ================================================================
# 🧠 Dynamic Topic Tracking with Social Media Data (COVID Tweets)
# Works with your dataset having columns ['date', 'text']
# ================================================================

# Install dependencies (run once if needed)
# !pip install bertopic sentence-transformers gensim pandas nltk

# ---------------------------------------------
# STEP 1: Import Libraries
# ---------------------------------------------
import pandas as pd
import re
import nltk
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from nltk.corpus import stopwords
from gensim.models.coherencemodel import CoherenceModel
from gensim.corpora import Dictionary
from gensim.models.ldamodel import LdaModel

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# ---------------------------------------------
# STEP 2: Load Dataset
# ---------------------------------------------
df = pd.read_csv(r"C:\Users\Prajnika\OneDrive\Documents\Python Scripts\text analytics\covid19_tweets.csv", lineterminator="\n")

print("✅ Dataset loaded successfully! Total rows:", len(df))
print("Columns available:", df.columns)

# ---------------------------------------------
# STEP 3: Select & Clean Relevant Columns
# ---------------------------------------------
# You have 'date' and 'text' columns already
df = df[['date', 'text']].dropna()
df['date'] = pd.to_datetime(df['date'], errors='coerce')

# ---------------------------------------------
# STEP 4: Preprocessing Function
# ---------------------------------------------
def clean_text(text):
    text = re.sub(r"http\S+", "", text)  # remove URLs
    text = re.sub(r"@\w+", "", text)     # remove mentions
    text = re.sub(r"#", "", text)        # remove hashtags
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    tokens = [word.lower() for word in text.split() if word.lower() not in stop_words]
    return " ".join(tokens)

df['clean_text'] = df['text'].astype(str).apply(clean_text)

# ---------------------------------------------
# STEP 5: Sampling for Speed (Balanced)
# ---------------------------------------------
df_sampled = df.groupby(df['date'].dt.to_period('M')).apply(
    lambda x: x.sample(min(len(x), 300), random_state=42)
).reset_index(drop=True)

print("✅ Sampled dataset size:", len(df_sampled))

docs = df_sampled['clean_text'].tolist()
timestamps = df_sampled['date'].tolist()

# ---------------------------------------------
# STEP 6: Train BERTopic Model (Dynamic Topic Modeling)
# ---------------------------------------------
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

topic_model = BERTopic(
    embedding_model=embedding_model,
    language="english",
    calculate_probabilities=True,
    verbose=True
)

topics, probs = topic_model.fit_transform(docs)

# ---------------------------------------------
# STEP 7: Track Topics Over Time
# ---------------------------------------------
topics_over_time = topic_model.topics_over_time(docs, timestamps, nr_bins=8)

# ---------------------------------------------
# STEP 8: Visualize Topic Evolution
# ---------------------------------------------
fig = topic_model.visualize_topics_over_time(topics_over_time)
fig.show()

# Save if interactive chart doesn’t appear
# fig.write_html("topic_evolution.html")

# ---------------------------------------------
# STEP 9: Print Sample Topics
# ---------------------------------------------
topic_info = topic_model.get_topic_info()
print("\n✅ Top Topics Found:")
print(topic_info.head(10))

print("\nExample topic words for Topic 1:")
print(topic_model.get_topic(1))

# ---------------------------------------------
# STEP 10: Evaluate Topic Coherence
# ---------------------------------------------
texts = [t.split() for t in df_sampled['clean_text']]
dictionary = Dictionary(texts)
corpus = [dictionary.doc2bow(t) for t in texts]

lda_model = LdaModel(corpus, num_topics=5, id2word=dictionary, passes=5)
coherence_model_lda = CoherenceModel(model=lda_model, texts=texts, dictionary=dictionary, coherence='c_v')
coherence_score = coherence_model_lda.get_coherence()
print(f"\n🧩 Topic Coherence Score: {coherence_score:.3f}")

print("\n✅ Dynamic topic tracking complete!")
