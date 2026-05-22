from flask import Flask, request, render_template_string
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# Load dataset
data = pd.read_csv("data.csv")

questions = data['question']
answers = data['answer']

# Convert text to vectors
vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(questions)

# Home Page
HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>AI Chatbot</title>
</head>
<body>

<h2>Retrieval Chatbot</h2>

<form method="POST">
    <input type="text" name="user_input" size="50">
    <input type="submit" value="Ask">
</form>

{% if response %}
<h3>Chatbot Response:</h3>
<p>{{ response }}</p>
{% endif %}

</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def home():

    response = ""

    if request.method == "POST":

        user_input = request.form["user_input"]

        # Transform user input
        user_vector = vectorizer.transform([user_input])

        # Similarity check
        similarity = cosine_similarity(user_vector, question_vectors)

        index = similarity.argmax()

        response = answers[index]

    return render_template_string(HTML_PAGE, response=response)

if __name__ == "__main__":
    app.run(debug=True)