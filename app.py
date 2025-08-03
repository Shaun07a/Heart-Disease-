import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Page config
st.set_page_config(page_title="Heart Disease Data Viewer", layout="wide")

# Title
st.title("Heart Disease Dataset Dashboard")

# Load data with caching
@st.cache_data
def load_data():
    # Update this filename if your Excel file has a different name
    return pd.read_excel("heartdisease.xlsx")

# Load the dataset
data = load_data()

# Show the raw data
if st.checkbox("Show Raw Data"):
    st.subheader("Raw Dataset")
    st.write(data)

# Data Overview
st.subheader("Data Overview")
st.write("Shape of the dataset:", data.shape)
st.write("Columns:", list(data.columns))
st.write(data.describe())

# Sidebar: filter by age
st.sidebar.header("Filter by Age")
age_filter = st.sidebar.slider("Select Age Range", int(data['age'].min()), int(data['age'].max()), (40, 60))
filtered_data = data[(data['age'] >= age_filter[0]) & (data['age'] <= age_filter[1])]

st.subheader(f"Filtered Data (Age {age_filter[0]} - {age_filter[1]})")
st.write(filtered_data)

# Plotting
st.subheader("Visualizations")

# Gender distribution
fig1, ax1 = plt.subplots()
sns.countplot(x='sex', data=filtered_data, ax=ax1)
ax1.set_title("Gender Distribution")
ax1.set_xlabel("Sex (0 = Female, 1 = Male)")
st.pyplot(fig1)

# Chest pain types
fig2, ax2 = plt.subplots()
sns.countplot(x='cp', data=filtered_data, ax=ax2)
ax2.set_title("Chest Pain Types")
ax2.set_xlabel("Chest Pain Type (cp)")
st.pyplot(fig2)

# Correlation heatmap
if st.checkbox("Show Correlation Heatmap"):
    st.subheader("Correlation Heatmap")
    fig3, ax3 = plt.subplots(figsize=(12, 8))
    sns.heatmap(filtered_data.corr(), annot=True, cmap='coolwarm', ax=ax3)
    st.pyplot(fig3)

# Footer
st.markdown("---")
st.markdown("Developed for ANN Task | Streamlit + Excel Integration")
