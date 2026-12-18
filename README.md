# 🛡️ Spam Email Detection
### AI-Powered Email Classification Using Machine Learning & NLP

<p align="center">
  <img src="count_spam.png" alt="Spam Email Distribution" width="650">
</p>

<p align="center">
  <b>A Machine Learning project that automatically detects spam emails using TF-IDF and Logistic Regression, with an interactive Streamlit web application.</b>
</p>

---

## 📌 Project Overview

Spam Email Detection is a Machine Learning project designed to classify email messages into two categories:

- **Spam (1):** Unwanted or suspicious email messages.
- **Normal Email (0):** Legitimate email messages.

The project uses Natural Language Processing (NLP) techniques to transform text into numerical features and a Logistic Regression model to classify incoming emails.

An interactive web application built with Streamlit allows users to test email messages and view prediction results in real time.

## ✨ Features

- Email Spam Classification.
- TF-IDF Text Feature Extraction.
- Logistic Regression Classification.
- Spam Probability Estimation.
- Adjustable Classification Threshold.
- Interactive Streamlit Dashboard.
- Recent Detection History.
- Dataset Statistics and Visualization.
- Saved Machine Learning Pipeline for Faster Predictions.

## 🧠 Machine Learning Workflow

The project follows these steps:

**1. Data Collection**
- Load the email dataset using Pandas.
- Explore the dataset and its distribution.

**2. Data Preprocessing**
- Prepare email text for machine learning.
- Separate text features and target labels.

**3. Feature Extraction**
- Apply TF-IDF Vectorization.
- Convert email messages into numerical representations.
- Use English stop-word removal.

**4. Model Training**
- Train a Logistic Regression classifier.
- Split the dataset into training and testing sets (80/20).
- Use stratified splitting with random state 42.

**5. Model Saving**
- Save the complete trained pipeline using Joblib.
- Store the model in `spam_pipeline.pkl`.

**6. Deployment**
- Build an interactive Streamlit application.
- Deploy the application using Streamlit Community Cloud.

## 🛠️ Technologies & Tools

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning |
| TF-IDF | Text feature extraction |
| Logistic Regression | Classification algorithm |
| Joblib | Model serialization |
| Matplotlib | Data visualization |
| Streamlit | Web application |

## 📊 Dataset Description

The project uses `spam_emails.csv`.

The dataset contains the following main columns:

| Column | Description |
|---|---|
| `text` | Email message content |
| `spam` | Target classification label |

**Target labels:**
- `0` = Normal Email
- `1` = Spam

## 📈 Data Visualization

The project includes a visualization of the distribution of spam and normal emails.

![Spam Email Distribution](count_spam.png)

## 📂 Project Structure

```text
spam_email_detection/
│
├── Spam_Filter.ipynb
│
├── app.py
│
├── spam_emails.csv
│
├── spam_pipeline.pkl
│
├── count_spam.png
│
├── requirements.txt
│
└── README.md
```

## 💻 Installation & Local Setup

### 1. Clone the Repository

```bash
git clone https://github.com/JosephBotros47/spam_email_detection.git
```

### 2. Navigate to the Project Directory

```bash
cd spam_email_detection
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

The application will automatically open in your browser.

## 🌐 Deployment – Streamlit Community Cloud

This project can be deployed using Streamlit Community Cloud.

### Deployment Steps

1. Open [Streamlit Community Cloud](https://share.streamlit.io/).
2. Sign in using your GitHub account.
3. Click **Create App**.
4. Select the repository:

   `JosephBotros47/spam_email_detection`

5. Select the branch:

   `main`

6. Set the main file path:

   `app.py`

7. Click **Deploy**.

After deployment, Streamlit will generate a public URL for the application.

**Important:** Make sure that `spam_pipeline.pkl` and `requirements.txt` are available in the repository before deployment.

## 📦 Saved Model

The project uses:

```text
spam_pipeline.pkl
```

This file contains the complete trained Machine Learning pipeline, including:

- TF-IDF Vectorizer.
- Logistic Regression Classifier.

The saved pipeline allows the application to classify new email messages without retraining the model every time it runs.

## 🖥️ Web Application

The Streamlit application provides:

**Email Detector**
- Enter or paste an email message.
- Analyze the message.
- Display the predicted classification.
- Show the estimated spam probability.

**Detection Settings**
- Adjust the classification threshold.
- Clear detection history.

**Dataset Overview**
- View the total number of emails.
- View spam and normal email counts.
- Explore the dataset distribution.
- Preview sample email records.

## 🎯 Project Objectives

- Apply Machine Learning to a real-world text classification problem.
- Understand Natural Language Processing concepts.
- Implement TF-IDF feature extraction.
- Build a Logistic Regression classification model.
- Save and reuse a trained Machine Learning pipeline.
- Develop and deploy an interactive ML web application.

## 👨‍💻 Author

**Joseph Botros**

GitHub: [@JosephBotros47](https://github.com/JosephBotros47)

Project Repository: [Spam Email Detection](https://github.com/JosephBotros47/spam_email_detection)

## 📄 License

This project is developed for educational and Machine Learning purposes.

---

<p align="center">
  <b>Built with Python, Machine Learning & Streamlit ❤️</b>
</p>
