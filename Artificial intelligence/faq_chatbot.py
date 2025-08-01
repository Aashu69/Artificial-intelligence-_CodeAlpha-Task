import nltk
import string
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('punkt')
nltk.download('stopwords')

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Step 1: Sample FAQ Dataset
faq_data = {
    "What are your business hours?": "We are open from 9 AM to 6 PM, Monday to Friday.",
    "How do I reset my password?": "To reset your password, click on 'Forgot Password' at login.",
    "Where are you located?": "We are located at 123 Main Street, New Delhi.",
    "What is your return policy?": "You can return any item within 30 days of purchase.",
    "Do you offer technical support?": "Yes, we offer 24/7 technical support via chat and email.",
    "How can I contact customer service?": "You can contact us at support@example.com or call 123-456-7890."
}

# Step 2: Preprocess Text
def preprocess(text):
    text = text.lower()
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    tokens = [t for t in tokens if t not in stop_words and t not in string.punctuation]
    return " ".join(tokens)

questions = list(faq_data.keys())
answers = list(faq_data.values())
preprocessed_questions = [preprocess(q) for q in questions]

# Step 3: Vectorize using TF-IDF
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(preprocessed_questions)

# Step 4: Chat Function
def chatbot_response(user_input):
    user_input_clean = preprocess(user_input)
    user_vec = vectorizer.transform([user_input_clean])
    similarity = cosine_similarity(user_vec, X)
    index = np.argmax(similarity)

    if similarity[0][index] > 0.3:
        return answers[index]
    else:
        return "I'm sorry, I don't have an answer for that. Please contact support."

# Step 5: Run Chat
print("💬 Welcome to the FAQ Chatbot! (type 'exit' to quit)")
while True:
    user_input = input("You: ")
    if user_input.lower() == 'exit':
        print("👋 Goodbye!")
        break
    response = chatbot_response(user_input)
    print("Bot:", response)
