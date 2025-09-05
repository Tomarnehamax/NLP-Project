#!/usr/bin/env python
# coding: utf-8

# In[ ]:


#Task-1 Data Exploration


# In[28]:


import re
import pandas as pd
import string
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
nltk.download('punkt_tab')
nltk.download('stopwords')


# In[29]:


df= pd.read_csv("text_class - text_class.csv")


# In[30]:


print(df.head())


# In[31]:


# Total number of rows
print("\nTotal number of rows:", len(df))


# In[32]:


# Counting of unique labels
print("Unique label counts:\n", df['label'].value_counts())


# In[33]:


#Task 2: Preprocessing Text Data


# In[34]:


stop_words = set(stopwords.words('english'))


# In[37]:


def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in stop_words]
    return ' '.join(tokens)


# In[40]:


df['processed_text'] = df['text'].apply(clean_text)


# In[45]:


print(df[['label', 'processed_text']].head())


# In[46]:


-


# In[56]:


from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

#creating the bow model
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df['processed_text'])
y = df['label']


# In[57]:


# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# In[58]:


# Train logistic regression model
model = LogisticRegression()
model.fit(X_train, y_train)


# In[59]:


# Predict and evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)


# In[60]:


print("Accuracy on test set:", accuracy)
print("Test Prediction:", y_pred)
print("Actual Labels:   ", y_test.values)


# In[61]:


'''explaination 
1)Logistic Regression was trained on a small dataset.

2)Achieved 50% accuracy, which is reasonable given the small dataset (only 2 test samples).

3) More data and better features  would likely improve performance.'''


# In[ ]:


'''A confusion matrix shows how many predictions were correct 
and where the model made mistakes by comparing predicted vs actual labels.
It helps you see which classes are being confused with each other.
You can identify if the model is failing to detect a class at all.
IN this model we have one wrong prediction 'Positive' prediction but  the actual 'label' was negative.'''

