{
  "intents": [
    {
      "tag": "greeting",
      "patterns": ["Hi", "Hello", "Hey", "Good morning"],
      "responses": ["Hello!", "Hi there!", "How can I help you?"]
    },
    {
      "tag": "goodbye",
      "patterns": ["Bye", "See you", "Goodbye"],
      "responses": ["Bye!", "Take care!", "See you again!"]
    },
    {
      "tag": "thanks",
      "patterns": ["Thanks", "Thank you", "That's helpful"],
      "responses": ["You're welcome!", "Happy to help!"]
    },
    {
      "tag": "about",
      "patterns": ["Who are you?", "What is this chatbot?"],
      "responses": ["I am an AI chatbot built using Python and NLP."]
    }
  ]
}




import json
import random
import nltk
import numpy as np
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

nltk.download('punkt')

stemmer = PorterStemmer()

# Load intents
with open("intents.json") as file:
    intents = json.load(file)

sentences = []
labels = []

for intent in intents["intents"]:
    for pattern in intent["patterns"]:
        sentences.append(pattern)
        labels.append(intent["tag"])

# Preprocess function
def preprocess(text):
    tokens = nltk.word_tokenize(text.lower())
    return " ".join([stemmer.stem(word) for word in tokens])

sentences = [preprocess(s) for s in sentences]

# Vectorization
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(sentences)

# Encode labels
tags = list(set(labels))
y = np.array([tags.index(label) for label in labels])

# Train model
model = LogisticRegression()
model.fit(X, y)

# Chat response function
def chatbot_response(text):
    text = preprocess(text)
    vector = vectorizer.transform([text])
    prediction = model.predict(vector)[0]
    tag = tags[prediction]

    for intent in intents["intents"]:
        if intent["tag"] == tag:
            return random.choice(intent["responses"])

    return "Sorry, I didn't understand."

# Console chatbot
if __name__ == "__main__":
    print("Chatbot is running (type 'quit' to stop)")
    while True:
        user_input = input("You: ")
        if user_input.lower() == "quit":
            break
        print("Bot:", chatbot_response(user_input))


from flask import Flask, request, jsonify
from chatbot import chatbot_response

app = Flask(__name__)

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    user_message = data["message"]
    response = chatbot_response(user_message)
    return jsonify({"response": response})

if __name__ == "__main__":
    app.run(debug=True)