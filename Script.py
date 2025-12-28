import PyPDF2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
import streamlit as st
import openai

open_ai_key = "Your_API_key_here"

def load_data():
    # Load Excel data
    sales = pd.read_excel(io='sales_transactions_2022_2024.xlsx')
    # Load CSV
    feedback_df = pd.read_csv('customer_feedback_large.csv')

    # Read text file
    with open("market_trends_extended.txt") as f:
        fd = f.read()

    # Read PDF
    reader = PyPDF2.PdfReader('board_meeting_summary_long.pdf')
    pdf_text = ""
    for page in reader.pages:
        pdf_text += page.extract_text()

    return sales, feedback_df, fd, pdf_text

# Load the data
sales_df, feedback_df, market_text, pdf_text = load_data()

# Preprocessing
sales_df['Date'] = pd.to_datetime(sales_df['Date'])
sales_df['Year'] = sales_df['Date'].dt.year
sales_df['Month'] = sales_df['Date'].dt.to_period('M')
sales_df['Quarter'] = sales_df['Date'].dt.to_period('Q')

top_product = sales_df.groupby('Product')['Revenue'].sum().sort_values(ascending=False).idxmax()
region_pref = sales_df.groupby('Region')['Revenue'].sum()
product_unit = sales_df.groupby('Product')['Units Sold'].sum()
feedback_summary = feedback_df['Feedback'].value_counts()

# Streamlit UI
st.set_page_config(page_title="Sales AI Agent Bot", layout="wide")
st.title("AI Agent for Sales")
st.markdown("Know Anything about Company Performance")

query = st.text_area("Ask your Question here", height=120)

if st.button("Get Insight from Agent") and query and open_ai_key:
    client = openai.OpenAI(api_key=open_ai_key)

    prompt = f"""You are a business analyst AI.
Here is the business context:

Top Product by Revenue:
{top_product}

Unit Sold Per Product:
{product_unit.to_string()}

Revenue By Region:
{region_pref.to_string()}

Market Trend Highlights:
{market_text[:1000]}

Board Meeting Summary:
{pdf_text[:1000]}

Feedback Summary Of The Customers:
{feedback_summary.to_string()}

Now answer this question:
{query}
"""

    with st.spinner("Analyzing..........."):
        try:
            response = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
            st.success("Response from AI Agent: ")
            st.success(response.choices[0].message.content)
        except Exception as e:
            st.error(f"Error: {e}")
